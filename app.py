"""검색 API

python app.py load   카톡·디스코드 색인 + 노션 페이지를 docfinder.db로 적재
uvicorn app:app      GET /search, POST /correction

한국어는 조사가 붙어서 공백 단위로는 잘 안 맞기 때문에 문자 2-gram 겹침 비율로 점수를 매긴다.
"""
import json, re, sqlite3, sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from parse_kakao import URL, bigrams, similarity

DB = "docfinder.db"
NOTION_ID = re.compile(r"([0-9a-f]{32})(?:[?#]|$)")

# (주소에 포함된 문자열, 카드 표시 이름, 검색용 설명)
# 링크만 있는 메시지는 한글이 없어서 설명이 없으면 검색에 안 걸린다.
LINK_KINDS = [
    ("discord.gg", "디스코드 초대", "디스코드 서버 초대"),
    ("discord.com", "디스코드", "디스코드"),
    ("when2meet.com", "when2meet", "가능한 시간 조율 체크"),
    ("forms.gle", "구글폼", "구글폼 신청서 지원서 설문"),
    ("docs.google.com/forms", "구글폼", "구글폼 신청서 지원서 설문"),
    ("docs.google.com/spreadsheets", "구글 시트", "구글 스프레드시트 시트"),
    ("docs.google.com/document", "구글 문서", "구글 문서"),
    ("docs.google.com/presentation", "구글 슬라이드", "구글 슬라이드 발표 자료"),
    ("drive.google.com", "구글 드라이브", "구글 드라이브 폴더 파일"),
    ("open.kakao.com", "오픈채팅", "카카오 오픈채팅방"),
    ("instagram.com", "인스타그램", "인스타그램 홍보"),
    ("notion.so", "노션", "노션 페이지"),
    ("notion.site", "노션", "노션 페이지"),
    ("figma.com", "피그마", "피그마 디자인"),
    ("github.com", "깃허브", "깃허브 저장소"),
    ("zoom.us", "줌", "줌 화상 회의"),
    ("youtube.com", "유튜브", "유튜브 영상"),
    ("youtu.be", "유튜브", "유튜브 영상"),
]

# 검색 옵션. 옵션별 효과는 compare.py의 search_ablation으로 측정한다.
FEATURES = {"link_desc", "dedup"}
STOPWORDS = ["링크", "주소", "어디", "어딨", "뭐였", "뭐더라", "있었", "있던", "그거", "거", "것", "좀", "관련"]


def load_titles():
    p = Path("data/notion/links.csv")
    return dict(pd.read_csv(p).values) if p.exists() else {}


def link_kind(url):
    return next(((label, desc) for key, label, desc in LINK_KINDS if key in url), (None, ""))


def link_label(url, titles):
    """노션 페이지 이름 > 링크 종류 > 도메인 순으로 표시 이름을 정한다."""
    if not url:
        return None
    m = NOTION_ID.search(url.split("?")[0].rstrip("/") + "?")
    if m and m[1] in titles:
        return titles[m[1]]
    return link_kind(url)[0] or urlparse(url).netloc


def kakao_docs():
    p = Path("results/index_all.csv")
    if p.exists():
        return pd.read_csv(p, encoding="utf-8-sig")
    # 색인이 없으면 test 정답 양성만 사용 (LLM 없이 실행할 때)
    ext = pd.read_csv("results/extraction.csv", encoding="utf-8-sig")
    test = pd.read_csv("data/test.csv", encoding="utf-8-sig")[["id", "text", "is_relevant"]]
    df = ext.merge(test, on="id")
    return df[df["is_relevant"] == 1].assign(keywords=None, link_purpose=None)


def load_notion_pages():
    """pages.csv를 카톡 문서와 같은 칸으로 맞춘다. id는 카톡과 겹치지 않게 음수."""
    p = Path("data/notion/pages.csv")
    if not p.exists():
        return pd.DataFrame(columns=["id", "source", "text"])
    pg = pd.read_csv(p).fillna({"text": ""})
    return pd.DataFrame({
        "id": [-(i + 1) for i in range(len(pg))], "source": "notion", "timestamp": pg["edited"],
        "text": pg["text"], "project_name": pg["title"], "file_type": "노션", "location_url": pg["url"],
        "link_label": pg["title"], "location_hint": None, "due_date": None, "key_info": None,
        "links": [json.dumps([{"url": u, "label": t}], ensure_ascii=False) for u, t in zip(pg["url"], pg["title"])],
    })


def discord_docs():
    p = Path("results/index_discord.csv")
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, encoding="utf-8-sig").assign(source="discord")


def build_db():
    df = pd.concat([kakao_docs().assign(source="kakao"), discord_docs()], ignore_index=True)
    titles = load_titles()
    df["link_label"] = df["location_url"].map(lambda u: link_label(u if isinstance(u, str) else None, titles))
    urls = df["text"].map(lambda t: list(dict.fromkeys(URL.findall(t))))
    origin = df.get("message_url", pd.Series(index=df.index, dtype=object))
    df["links"] = [json.dumps(([{"url": o, "label": "디스코드 원문"}] if isinstance(o, str) else [])
                              + [{"url": u, "label": link_label(u, titles)} for u in us], ensure_ascii=False)
                   for us, o in zip(urls, origin)]
    df["link_desc"] = urls.map(lambda us: " ".join(dict.fromkeys(link_kind(u)[1] for u in us)).strip() or None)
    df.loc[df["location_hint"].fillna("").str.contains("http"), "location_hint"] = None
    notion = load_notion_pages()
    cols = ["id", "source", "timestamp", "text", "project_name", "file_type", "location_url", "link_label",
            "location_hint", "due_date", "key_info", "links", "keywords", "link_purpose", "link_desc"]
    with sqlite3.connect(DB) as con:
        pd.concat([df, notion]).reindex(columns=cols).to_sql("docs", con, if_exists="replace", index=False)
    print(f"카톡 {(df.source == 'kakao').sum()}건 + 디스코드 {(df.source == 'discord').sum()}건 + 노션 {len(notion)}건(본문 있음 {(notion.text.str.len() > 0).sum()}) → {DB} "
          f"(핵심어 {df.keywords.notna().sum()}건, 링크 목적 {df.link_purpose.notna().sum()}건)")


def strip_stopwords(q):
    kept = [w for w in q.split() if not any(w.startswith(s) and len(w) - len(s) <= 2 for s in STOPWORDS)]
    return " ".join(kept) or q


def search(q, k=10, features=None):
    on = FEATURES if features is None else features
    with sqlite3.connect(DB) as con:
        con.row_factory = sqlite3.Row
        docs = [dict(r) for r in con.execute("SELECT * FROM docs")]
    qg = bigrams(strip_stopwords(q) if "stopwords" in on else q)
    if not qg:
        return []

    def hit(s):
        return len(qg & bigrams(s)) / len(qg)

    meta_cols = ["project_name", "key_info", "location_hint", "link_label"]
    meta_cols += ["link_purpose"] if "link_purpose" in on else []
    meta_cols += ["keywords"] if "keywords" in on else []
    meta_cols += ["link_desc"] if "link_desc" in on else []
    for d in docs:
        body = d["text"] or ""
        if d.get("source") == "notion":
            # 본문이 길어서 대부분의 질문과 겹치므로 제목 비중을 높인다
            d["score"] = round(0.6 * hit(d["project_name"]) + 0.4 * hit(body), 3)
            continue
        meta = " ".join(str(d[c]) for c in meta_cols if d.get(c))
        if "weighted" in on:
            d["score"] = round(0.6 * hit(meta) + 0.4 * hit(body), 3)
        else:
            d["score"] = round(hit(meta + " " + body), 3)
    docs = [d for d in docs if d["score"] > 0]
    docs.sort(key=lambda d: (d["score"], d["timestamp"] or ""), reverse=True)
    if "dedup" in on:
        kept = []
        for d in docs:
            if not any(similarity((d["text"] or "")[:300], (x["text"] or "")[:300]) >= 0.8 for x in kept):
                kept.append(d)
            if len(kept) == k:
                break
        docs = kept
    return docs[:k]


def snippet(text, q, n=120):
    """짧으면 그대로, 길면 질문 낱말이 처음 나오는 줄부터 자른다."""
    if len(text) <= n:
        return text
    pos = min((i for w in q.split() if len(w) >= 2 and (i := text.find(w[:2])) >= 0), default=0)
    start = text.rfind("\n", 0, pos) + 1 if pos else 0
    return "…" + text[start:start + n - 1] if start else text[:n]


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])


@app.get("/search")
def api_search(q: str, k: int = 10):
    out = []
    for d in search(q, k):
        text = d.pop("text") or ""  # 응답에 원문 전체가 들어가지 않도록 먼저 꺼낸다
        links = json.loads(d.pop("links", None) or "[]")
        extra = {c: d.get(c) for c in ("keywords", "link_purpose", "link_desc")}
        out.append({**d, **extra, "source": d.get("source") or "kakao", "snippet": snippet(text, q), "links": links})
    return out


class Correction(BaseModel):
    id: int
    field: str
    value: str | None
    note: str | None = None


@app.post("/correction")
def api_correction(c: Correction):
    with open("data/corrections.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({**c.model_dump(), "at": datetime.now().isoformat(timespec="seconds")},
                           ensure_ascii=False) + "\n")
    return {"ok": True}


if Path("web/dist").exists():
    app.mount("/", StaticFiles(directory="web/dist", html=True), name="web")

if __name__ == "__main__" and sys.argv[1:] == ["load"]:
    build_db()
