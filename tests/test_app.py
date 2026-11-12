"""검색 API: 임시 폴더에 가짜 DB를 만들어 테스트 (실제 로그·DB 사용 안 함)"""
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

import app as app_module

DOCS = [
    {"id": 1, "timestamp": "2026-09-01 10:00", "text": "상벌점 노션 페이지 정리했습니다", "project_name": "상벌점",
     "file_type": "공지", "location_url": "https://www.notion.so/" + "a" * 32, "link_label": "부원 관리",
     "location_hint": None, "due_date": None, "key_info": None},
    {"id": 2, "timestamp": "2026-09-02 10:00", "text": "회의는 내일 저녁입니다", "project_name": "운영진 회의",
     "file_type": "회의", "location_url": None, "link_label": None, "location_hint": None,
     "due_date": "2026-09-03", "key_info": None},
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # docfinder.db, data/corrections.jsonl이 임시 폴더에 생김
    (tmp_path / "data").mkdir()
    cols = list(DOCS[0])
    with sqlite3.connect("docfinder.db") as con:
        con.execute(f"CREATE TABLE docs ({', '.join(cols)})")
        con.executemany(f"INSERT INTO docs VALUES ({', '.join('?' * len(cols))})", [tuple(d.values()) for d in DOCS])
    return TestClient(app_module.app)


def test_조사가_붙은_질문도_2gram으로_찾음(client):
    assert client.get("/search", params={"q": "상벌점은 어디"}).json()[0]["id"] == 1


def test_검색_응답_형식(client):
    r = client.get("/search", params={"q": "회의"}).json()[0]
    expected = {"id", "timestamp", "project_name", "file_type", "location_url", "link_label",
                "location_hint", "due_date", "key_info", "snippet", "score", "links", "source",
                "keywords", "link_purpose", "link_desc"}
    assert set(r) == expected  # web/src/types.ts의 SearchResult와 같아야 함
    assert len(r["snippet"]) <= 120


def test_겹치는_글자가_없으면_빈_결과(client):
    assert client.get("/search", params={"q": "xyz"}).json() == []


def test_수정_요청은_jsonl에_저장만(client, tmp_path):
    body = {"id": 2, "field": "due_date", "value": "2026-09-04"}
    assert client.post("/correction", json=body).json() == {"ok": True}
    lines = (tmp_path / "data" / "corrections.jsonl").read_text(encoding="utf-8").splitlines()
    saved = json.loads(lines[0])
    assert saved["id"] == 2 and saved["value"] == "2026-09-04" and "at" in saved


def test_수정_요청_형식_오류는_422(client):
    assert client.post("/correction", json={"field": "due_date"}).status_code == 422


def test_노션_URL은_페이지_이름_없으면_도메인():
    titles = {"b" * 32: "회의록"}
    assert app_module.link_label(f"https://www.notion.so/ws/Title-{'b' * 32}?source=copy_link", titles) == "회의록"
    assert app_module.link_label("https://forms.gle/abc", titles) == "구글폼"  # 주소 종류 이름
    assert app_module.link_label("https://example.com/x", titles) == "example.com"
    assert app_module.link_label(None, titles) is None


def test_노션_본문만_겹치면_점수가_제목_일치보다_낮음(client):
    with sqlite3.connect("docfinder.db") as con:
        con.execute("ALTER TABLE docs ADD COLUMN source")
        con.execute("ALTER TABLE docs ADD COLUMN links")
        con.execute("INSERT INTO docs (id, source, timestamp, text, project_name, file_type) VALUES "
                    "(-1, 'notion', '2026-09-05 10:00', '상벌점 기준은 아래와 같습니다\n지각 시 벌점 1점', '운영 규칙', '노션')")
    r = client.get("/search", params={"q": "상벌점 지각"}).json()
    notion = next(d for d in r if d["source"] == "notion")
    assert notion["score"] <= 0.4  # 본문만 일치하면 상한 0.4 (긴 본문이 모든 질문 1위를 차지하지 않게)
    assert notion["links"] == [] and len(notion["snippet"]) <= 120
