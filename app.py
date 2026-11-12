"""검색 API (PROJECT.md 5절)
python app.py load   : results/index_all.csv(없으면 extraction.csv + test.csv) + 노션 → docfinder.db (SQLite 한 파일)
uvicorn app:app      : GET /search?q=, POST /correction (→ data/corrections.jsonl, 저장만)

검색: 한국어는 조사가 붙어("제안서는") 공백 토큰이 잘 안 맞음 → 문자 2-gram 겹침 비율로 점수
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


def load_titles():
    p = Path("data/notion/links.csv")
    return dict(pd.read_csv(p).values) if p.exists() else {}


# 링크 주소 → (카드에 보일 이름, 검색용 설명). "https://discord.gg/..." 한 줄짜리 메시지는 한글이 없어
# "디스코드 초대 링크"로 검색해도 글자가 하나도 안 겹쳤음 → 주소 종류별 설명을 검색 대상에 넣음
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


def link_kind(url):
    return next(((label, desc) for key, label, desc in LINK_KINDS if key in url), (None, ""))


def link_label(url, titles):
    """노션 URL의 32자리 ID → 페이지 이름. 매칭이 없으면 주소 종류(구글폼 등), 그것도 없으면 도메인"""
    if not url:
        return None
    m = NOTION_ID.search(url.split("?")[0].rstrip("/") + "?")
    if m and m[1] in titles:
        return titles[m[1]]
    return link_kind(url)[0] or urlparse(url).netloc


def kakao_docs():
    """index_all.py 결과(카톡 전체 중 분류기가 고른 메시지 + LLM 핵심어)가 있으면 그걸 쓰고,
    없으면 예전처럼 test 정답 라벨의 양성만 씀 (LLM 없이도 실행되게)"""
    p = Path("results/index_all.csv")
    if p.exists():
        return pd.read_csv(p, encoding="utf-8-sig")
    ext = pd.read_csv("results/extraction.csv", encoding="utf-8-sig")
    test = pd.read_csv("data/test.csv", encoding="utf-8-sig")[["id", "text", "is_relevant"]]
    df = ext.merge(test, on="id")
    return df[df["is_relevant"] == 1].assign(keywords=None, link_purpose=None)


def build_db():
    df = kakao_docs()
    titles = load_titles()
    df["link_label"] = df["location_url"].map(lambda u: link_label(u if isinstance(u, str) else None, titles))
    # 대표 링크(location_url)는 하나뿐이라, 링크가 여러 개인 공고(인스타·노션·지원폼 등)는 나머지가 안 보였음
    # → 원문의 모든 링크를 [{url, label}] JSON으로 따로 저장해 화면에 전부 보여 줌
    urls = df["text"].map(lambda t: list(dict.fromkeys(URL.findall(t))))
    df["links"] = urls.map(lambda us: json.dumps([{"url": u, "label": link_label(u, titles)} for u in us],
                                                 ensure_ascii=False))
    df["link_desc"] = urls.map(lambda us: " ".join(dict.fromkeys(link_kind(u)[1] for u in us)).strip() or None)
    df.loc[df["location_hint"].fillna("").str.contains("http"), "location_hint"] = None  # extract.clean과 같은 규칙
    df["source"] = "kakao"
    notion = load_notion_pages()
    cols = ["id", "source", "timestamp", "text", "project_name", "file_type", "location_url", "link_label",
            "location_hint", "due_date", "key_info", "links", "keywords", "link_purpose", "link_desc"]
    with sqlite3.connect(DB) as con:
        pd.concat([df, notion]).reindex(columns=cols).to_sql("docs", con, if_exists="replace", index=False)
    print(f"카톡 {len(df)}건 + 노션 {len(notion)}건(본문 있음 {(notion.text.str.len() > 0).sum()}) → {DB} "
          f"(핵심어 {df.keywords.notna().sum()}건, 링크 목적 {df.link_purpose.notna().sum()}건)")


def load_notion_pages():
    """notion_sync.py가 만든 pages.csv(마스킹된 본문) → 카톡 메시지와 같은 칸으로 맞춤
    id는 카톡 id와 겹치지 않게 음수, 정정(POST /correction) 대상은 아님"""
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


# 검색 개선 후보. compare.py가 하나씩 켜 보며 Top-k 변화를 잼 (results/search_ablation.csv)
# 카톡 108건 + 노션 36건, 질문 15개 기준으로
#   link_desc     : Top-1 0.600 → 0.667, Top-3 0.733 → 0.867 → 채택
#   dedup         : 수치 변화 없음, 같은 링크를 다시 올린 메시지가 두 번 안 보임 → 채택 (화면 품질)
#   link_purpose  : Top-1 -1건 ("대면 면접" 질문에 "비대면 면접" 링크가 1위) → 점수에는 안 쓰고 카드에만 표시
#   keywords      : Top-1 -1건 (LLM이 앞뒤 대화에서 끌어온 낱말이 "올려봐" 같은 메시지에 붙음) → 안 씀
#   weighted : Top-1 -1건, stopwords : 변화 없음 → 끔
FEATURES = {"link_desc", "dedup"}
# 질문에 자주 붙지만 어떤 자료인지는 알려 주지 않는 말 ("~링크 어디였지")
STOPWORDS = ["링크", "주소", "어디", "어딨", "뭐였", "뭐더라", "있었", "있던", "그거", "거", "것", "좀", "관련"]


def strip_stopwords(q):
    kept = [w for w in q.split() if not any(w.startswith(s) and len(w) - len(s) <= 2 for s in STOPWORDS)]
    return " ".join(kept) or q  # 다 지워지면 원래 질문 그대로


def search(q, k=10, features=None):
    on = FEATURES if features is None else features
    with sqlite3.connect(DB) as con:
        con.row_factory = sqlite3.Row
        docs = [dict(r) for r in con.execute("SELECT * FROM docs")]
    qg = bigrams(strip_stopwords(q) if "stopwords" in on else q)
    if not qg:
        return []

    def hit(s):
        return len(qg & bigrams(s)) / len(qg)  # 질문 2-gram 중 문서에 있는 비율

    meta_cols = ["project_name", "key_info", "location_hint", "link_label"]
    meta_cols += ["link_purpose"] if "link_purpose" in on else []
    meta_cols += ["keywords"] if "keywords" in on else []
    meta_cols += ["link_desc"] if "link_desc" in on else []
    for d in docs:
        body = d["text"] or ""
        if d.get("source") == "notion":
            # 노션 본문은 수천 자라 아무 질문에나 2-gram이 다 들어 있음 → 제목 60% + 본문 40%로 점수 상한을 둠
            d["score"] = round(0.6 * hit(d["project_name"]) + 0.4 * hit(body), 3)
            continue
        meta = " ".join(str(d[c]) for c in meta_cols if d.get(c))
        if "weighted" in on:
            # 추출 필드·핵심어(사람/LLM이 정리한 말) 60% + 원문 40%: 원문의 군더더기만 겹친 메시지가 덜 올라옴
            d["score"] = round(0.6 * hit(meta) + 0.4 * hit(body), 3)
        else:
            d["score"] = round(hit(meta + " " + body), 3)
    docs = [d for d in docs if d["score"] > 0]
    docs.sort(key=lambda d: (d["score"], d["timestamp"] or ""), reverse=True)  # 점수가 같으면 최신 먼저
    if "dedup" in on:
        # 같은 공지를 여러 번 올렸거나 카톡·노션에 같이 올린 경우 → 점수 높은(같으면 최신) 하나만
        kept = []
        for d in docs:
            if not any(similarity((d["text"] or "")[:300], (x["text"] or "")[:300]) >= 0.8 for x in kept):
                kept.append(d)
            if len(kept) == k:
                break
        docs = kept
    return docs[:k]


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])


def snippet(text, q, n=120):
    """카톡 메시지는 앞부분, 긴 노션 본문은 질문 낱말이 처음 나오는 줄부터 보여 줌"""
    if len(text) <= n:
        return text
    pos = min((i for w in q.split() if len(w) >= 2 and (i := text.find(w[:2])) >= 0), default=0)
    start = text.rfind("\n", 0, pos) + 1 if pos else 0
    return "…" + text[start:start + n - 1] if start else text[:n]


@app.get("/search")
def api_search(q: str, k: int = 10):
    out = []
    for d in search(q, k):
        text = d.pop("text") or ""  # pop을 먼저 해야 원문 전체가 응답에 섞이지 않음 (pytest로 발견)
        links = json.loads(d.pop("links", None) or "[]")
        extra = {c: d.get(c) for c in ("keywords", "link_purpose", "link_desc")}  # 예전 DB에 없어도 칸은 항상 있게
        out.append({**d, **extra, "source": d.get("source") or "kakao", "snippet": snippet(text, q), "links": links})
    return out


class Correction(BaseModel):
    id: int
    field: str
    value: str | None
    note: str | None = None


@app.post("/correction")
def api_correction(c: Correction):
    # 저장만 함 (재학습은 범위 밖)
    with open("data/corrections.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({**c.model_dump(), "at": datetime.now().isoformat(timespec="seconds")},
                           ensure_ascii=False) + "\n")
    return {"ok": True}


if Path("web/dist").exists():  # 빌드 후에는 한 서버에서 화면까지 서빙
    app.mount("/", StaticFiles(directory="web/dist", html=True), name="web")

if __name__ == "__main__" and sys.argv[1:] == ["load"]:
    build_db()
