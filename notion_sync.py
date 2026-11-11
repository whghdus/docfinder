"""노션 공식 API → data/notion/links.csv(page_id, title), schedule.csv(name, start, end)
python notion_sync.py

손으로 내보낸 파일을 정리하던 prep_notion.py를 대신합니다. 출력 형식이 같아서 app.py, compare.py는 그대로 씁니다.
- links.csv: Integration에 공유된 모든 페이지·데이터베이스의 이름 (검색 결과에서 노션 URL → 페이지 이름)
- schedule.csv: 일정 데이터베이스의 이름·날짜 (추출 마감일 대조)

준비 (.env, 커밋 금지)
  NOTION_TOKEN=secret_...            # notion.so/my-integrations 에서 만든 내부 Integration 토큰
  NOTION_SCHEDULE_DB=<32자리 ID>      # 일정 데이터베이스 URL의 ID
  NOTION_DATE_PROP=날짜               # (선택) 일정 DB의 날짜 속성 이름, 기본 "날짜"
노션에서 공유할 페이지마다 ··· → 연결(Connections) → 이 Integration 추가. 공유하지 않은 페이지는 API로 보이지 않습니다.
* 가져오는 것은 페이지 제목과 일정뿐, 본문은 읽지 않습니다.
"""
import json, os, urllib.request
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

API = "https://api.notion.com/v1"
VERSION = "2022-06-28"  # 데이터베이스 query를 그대로 쓰는 버전


def make_post(token):
    def post(path, body):
        req = urllib.request.Request(f"{API}{path}", data=json.dumps(body).encode(), method="POST", headers={
            "Authorization": f"Bearer {token}", "Notion-Version": VERSION, "Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=30))
    return post


def paginate(post, path, body):
    """노션은 한 번에 최대 100개씩 줌 → next_cursor로 끝까지 받기"""
    cursor = None
    while True:
        res = post(path, {**body, "page_size": 100, **({"start_cursor": cursor} if cursor else {})})
        yield from res["results"]
        if not res.get("has_more"):
            return
        cursor = res["next_cursor"]


def plain(rich):
    return "".join(t.get("plain_text", "") for t in rich or []).strip()


def title_of(obj):
    if obj["object"] == "database":
        return plain(obj.get("title"))
    for prop in obj.get("properties", {}).values():  # 페이지 제목은 type이 title인 속성에 있음
        if prop.get("type") == "title":
            return plain(prop["title"])
    return ""


def fetch_links(post):
    rows = [(o["id"].replace("-", ""), title_of(o)) for o in paginate(post, "/search", {})]  # URL 속 ID는 하이픈 없음
    return pd.DataFrame([r for r in rows if r[1]], columns=["page_id", "title"]).drop_duplicates("page_id")


def fetch_schedule(post, db_id, date_prop="날짜"):
    rows = []
    for page in paginate(post, f"/databases/{db_id}/query", {}):
        date = (page["properties"].get(date_prop) or {}).get("date")
        if not date or not date.get("start"):
            continue  # 날짜 없는 일정은 대조에 못 씀
        start = date["start"][:10]
        rows.append((title_of(page), start, (date.get("end") or start)[:10]))  # 하루짜리면 시작 = 종료
    return pd.DataFrame(rows, columns=["name", "start", "end"]).sort_values("start")


def main():
    load_dotenv()
    post = make_post(os.environ["NOTION_TOKEN"])
    Path("data/notion").mkdir(parents=True, exist_ok=True)
    links = fetch_links(post)
    links.to_csv("data/notion/links.csv", index=False)
    msg = f"links.csv: {len(links)}개"
    if db := os.getenv("NOTION_SCHEDULE_DB"):
        sched = fetch_schedule(post, db, os.getenv("NOTION_DATE_PROP", "날짜"))
        sched.to_csv("data/notion/schedule.csv", index=False)
        msg += f", schedule.csv: {len(sched)}개"
    print(msg)


if __name__ == "__main__":
    main()
