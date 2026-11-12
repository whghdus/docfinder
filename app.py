"""검색 API (PROJECT.md 5절)
python app.py load   : results/extraction.csv + data/test.csv → docfinder.db (SQLite 한 파일)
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
from parse_kakao import URL, bigrams

DB = "docfinder.db"
NOTION_ID = re.compile(r"([0-9a-f]{32})(?:[?#]|$)")


def load_titles():
    p = Path("data/notion/links.csv")
    return dict(pd.read_csv(p).values) if p.exists() else {}


def link_label(url, titles):
    """노션 URL의 32자리 ID → 페이지 이름. 매칭이 없으면 도메인만"""
    if not url:
        return None
    m = NOTION_ID.search(url.split("?")[0].rstrip("/") + "?")
    return titles.get(m[1]) if m and m[1] in titles else urlparse(url).netloc


def build_db():
    ext = pd.read_csv("results/extraction.csv", encoding="utf-8-sig")
    test = pd.read_csv("data/test.csv", encoding="utf-8-sig")[["id", "text", "is_relevant"]]
    df = ext.merge(test, on="id")
    # 지금은 사용자가 단 정답 라벨로 자료 공유 메시지만 남김. 3일차에 분류기 결과로 교체
    df = df[df["is_relevant"] == 1]
    titles = load_titles()
    df["link_label"] = df["location_url"].map(lambda u: link_label(u if isinstance(u, str) else None, titles))
    # 대표 링크(location_url)는 하나뿐이라, 링크가 여러 개인 공고(인스타·노션·지원폼 등)는 나머지가 안 보였음
    # → 원문의 모든 링크를 [{url, label}] JSON으로 따로 저장해 화면에 전부 보여 줌
    df["links"] = df["text"].map(lambda t: json.dumps(
        [{"url": u, "label": link_label(u, titles)} for u in dict.fromkeys(URL.findall(t))], ensure_ascii=False))
    df.loc[df["location_hint"].fillna("").str.contains("http"), "location_hint"] = None  # extract.clean과 같은 규칙
    df["source"] = "kakao"
    notion = load_notion_pages()
    cols = ["id", "source", "timestamp", "text", "project_name", "file_type", "location_url", "link_label",
            "location_hint", "due_date", "key_info", "links"]
    with sqlite3.connect(DB) as con:
        pd.concat([df, notion])[cols].to_sql("docs", con, if_exists="replace", index=False)
    print(f"카톡 {len(df)}건 + 노션 {len(notion)}건(본문 있음 {(notion.text.str.len() > 0).sum()}) → {DB} "
          f"(카톡 링크 {df.location_url.notna().sum()}개 중 노션 이름 매칭 {df.link_label.isin(titles.values()).sum()}개)")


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


def search(q, k=10):
    with sqlite3.connect(DB) as con:
        con.row_factory = sqlite3.Row
        docs = [dict(r) for r in con.execute("SELECT * FROM docs")]
    qg = bigrams(q)
    if not qg:
        return []
    def hit(s):
        return len(qg & bigrams(s)) / len(qg)  # 질문 2-gram 중 문서에 있는 비율

    for d in docs:
        if d.get("source") == "notion":
            # 노션 본문은 수천 자라 아무 질문에나 2-gram이 다 들어 있음 → 제목 60% + 본문 40%로 점수 상한을 둠
            d["score"] = round(0.6 * hit(d["project_name"]) + 0.4 * hit(d["text"] or ""), 3)
            continue
        # 원문 + 추출 필드 + 노션 페이지 이름을 합쳐서 2-gram 집합을 만듦
        hay = " ".join(str(d[c]) for c in ["text", "project_name", "key_info", "location_hint", "link_label"] if d[c])
        d["score"] = round(hit(hay), 3)
    docs = [d for d in docs if d["score"] > 0]
    docs.sort(key=lambda d: (d["score"], d["timestamp"]), reverse=True)  # 점수가 같으면 최신 메시지 먼저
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
        out.append({**d, "source": d.get("source") or "kakao", "snippet": snippet(text, q), "links": links})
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
