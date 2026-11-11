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
