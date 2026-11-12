"""노션 동기화: 실제 API 대신 가짜 응답으로 테스트 (토큰·네트워크 불필요)"""
from notion_sync import fetch_links, fetch_schedule

PAGE_ID = "3c34531d-0387-8027-9a2c-f934e781b60c"


def page(pid, title, **props):
    return {"object": "page", "id": pid,
            "properties": {"이름": {"type": "title", "title": [{"plain_text": title}]}, **props}}


def fake_post(responses):
    """path별로 정해 둔 응답을 차례로 돌려주고, 받은 요청을 기록"""
    calls = []

    def post(path, body):
        calls.append((path, body))
        return responses[path].pop(0)
    post.calls = calls
    return post


def test_링크_하이픈_없는_ID와_제목_페이지네이션():
    post = fake_post({"/search": [
        {"results": [page(PAGE_ID, "운영진 정보")], "has_more": True, "next_cursor": "c1"},
        {"results": [{"object": "database", "id": "a" * 32, "title": [{"plain_text": "일정"}]},
                     page("b" * 32, "")],  # 제목 없는 페이지는 버림
         "has_more": False},
    ]})
    links = fetch_links(post)
    assert list(links.itertuples(index=False, name=None)) == [("3c34531d038780279a2cf934e781b60c", "운영진 정보"),
                                                              ("a" * 32, "일정")]
    assert post.calls[1][1]["start_cursor"] == "c1"  # 두 번째 요청은 다음 페이지


def test_지원자_페이지와_그_하위는_제외():
    def child(pid, title, parent):
        return {**page(pid, title), "parent": {"type": "page_id", "page_id": parent}}
    post = fake_post({"/search": [{"results": [
        page("1" * 32, "부원 관리"),
        page("2" * 32, "지원자 관리"),                 # 민감 키워드
        child("3" * 32, "1번 질문 정리", "2" * 32),     # 민감 페이지의 하위
        child("4" * 32, "홍길동", "1" * 32),            # 사람 이름 형태
        child("5" * 32, "상벌점", "1" * 32),            # 정상 하위
    ], "has_more": False}]})
    links = fetch_links(post)
    assert sorted(links["title"]) == ["부원 관리", "상벌점"]
    assert links.attrs["dropped"] == 3


def test_일정_하루짜리와_기간_날짜없음():
    post = fake_post({"/databases/db1/query": [{"results": [
        page("p1", "서류 모집", 날짜={"type": "date", "date": {"start": "2026-08-17", "end": "2026-08-28"}}),
        page("p2", "OT", 날짜={"type": "date", "date": {"start": "2026-09-11T19:00:00.000+09:00", "end": None}}),
        page("p3", "날짜 미정", 날짜={"type": "date", "date": None}),
    ], "has_more": False}]})
    sched = fetch_schedule(post, "db1")
    assert list(sched.itertuples(index=False, name=None)) == [("서류 모집", "2026-08-17", "2026-08-28"),
                                                              ("OT", "2026-09-11", "2026-09-11")]


def test_본문은_멘션을_멤버로_표는_칸을_잇고_하위페이지는_건너뜀():
    from notion_sync import block_texts

    def para(text, **extra):
        return {"type": "paragraph", "id": "x", "has_children": False,
                "paragraph": {"rich_text": [{"type": "text", "plain_text": text}]}, **extra}
    tree = {
        "/blocks/root/children?page_size=100": {"results": [
            {"type": "paragraph", "id": "m", "has_children": False, "paragraph": {"rich_text": [
                {"type": "mention", "mention": {"type": "user"}, "plain_text": "@홍길동"},
                {"type": "text", "plain_text": " 확인 부탁"}]}},
            {"type": "table", "id": "tbl", "has_children": True, "table": {}},
            {"type": "child_page", "id": "sub", "has_children": True, "child_page": {"title": "하위"}},
        ], "has_more": False},
        "/blocks/tbl/children?page_size=100": {"results": [
            {"type": "table_row", "id": "r1", "has_children": False,
             "table_row": {"cells": [[{"plain_text": "벌점"}], [{"plain_text": "지각"}]]}},
        ], "has_more": False},
    }
    texts = block_texts(lambda path: tree[path], "root")
    assert texts == ["@멤버 확인 부탁", "벌점 | 지각"]  # 실명 멘션 제거, 하위 페이지(sub)는 요청 안 함


def test_노션_마스킹은_일반_낱말을_깨지_않음():
    from notion_sync import mask_notion
    names = {"홍길동": "멤버1", "길동": "멤버1", "지원": "멤버2", "김지원": "멤버2"}
    out = mask_notion("홍길동 회장입니다. 지원해주셔서 감사합니다. ex) 이지원 확인했습니다. 지원님 010-1234-5678", names)
    assert out == "멤버1 회장입니다. 지원해주셔서 감사합니다. ex) 멤버2 확인했습니다. 멤버2님 [전화번호]"
