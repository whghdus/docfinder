"""노션 API 동기화

python notion_sync.py
  data/notion/links.csv      공유된 페이지 이름 (page_id, title)
  data/notion/schedule.csv   일정 DB (name, start, end)
  data/notion/pages.csv      페이지 본문 (마스킹 후)

.env
  NOTION_TOKEN         내부 Integration 토큰
  NOTION_SCHEDULE_DB   일정 데이터베이스 ID
  NOTION_DATE_PROP     일정 DB의 날짜 속성 이름 (기본 "날짜")

Integration에 연결된 페이지만 보인다. 민감한 제목의 페이지와 그 하위 페이지는 저장하지 않는다.
"""
import json, os, re, urllib.error, urllib.request
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from parse_kakao import SURNAMES, mask, name_variants

API = "https://api.notion.com/v1"
VERSION = "2022-06-28"


def make_post(token):
    def post(path, body):
        req = urllib.request.Request(f"{API}{path}", data=json.dumps(body).encode(), method="POST", headers={
            "Authorization": f"Bearer {token}", "Notion-Version": VERSION, "Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=30))
    return post


def make_get(token):
    def get(path):
        req = urllib.request.Request(f"{API}{path}", headers={"Authorization": f"Bearer {token}", "Notion-Version": VERSION})
        return json.load(urllib.request.urlopen(req, timeout=30))
    return get


def paginate(post, path, body):
    """next_cursor를 따라 끝까지 받는다 (한 번에 최대 100개)"""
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
    for prop in obj.get("properties", {}).values():
        if prop.get("type") == "title":
            return plain(prop["title"])
    return ""


# 지원자 페이지, 명단처럼 개인정보가 들어 있는 페이지를 제목으로 거른다
SENSITIVE = re.compile(r"지원자|면접|합격|평가|명단|코멘트|계좌|연락처|전화|학번|이메일|개인|닉네임")
NAME_LIKE = re.compile(r"[가-힣]{2,4}")
NAME_TOKEN = re.compile(r"(?<![가-힣])[가-힣]{3}(?![가-힣])")


def known_names():
    p = Path("data/names.txt")
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")] if p.exists() else []


NAMES = known_names()


def is_sensitive_title(title):
    if SENSITIVE.search(title) or any(n in title for n in NAMES):
        return True
    if NAME_LIKE.fullmatch(title) and title[0] in SURNAMES:
        return True
    # 성씨로 시작하는 3글자 낱말은 실명일 수 있어 제외 (일반 낱말이 일부 빠지는 건 감수)
    return any(t[0] in SURNAMES for t in NAME_TOKEN.findall(title))


def parent_id(obj):
    p = obj.get("parent", {})
    return (p.get("page_id") or p.get("database_id") or "").replace("-", "") or None


def fetch_links(post):
    objs = {o["id"].replace("-", ""): o for o in paginate(post, "/search", {})}
    titles = {pid: title_of(o) for pid, o in objs.items()}

    def blocked(pid, depth=0):
        """자기 자신이나 상위 페이지 중 하나라도 민감하면 제외 (상위는 공유된 범위 안에서만 따라감)"""
        if pid is None or pid not in objs or depth > 20:
            return False
        return is_sensitive_title(titles[pid]) or blocked(parent_id(objs[pid]), depth + 1)

    rows = [(pid, t) for pid, t in titles.items() if t and not blocked(pid)]
    df = pd.DataFrame(rows, columns=["page_id", "title"]).drop_duplicates("page_id")
    df.attrs["dropped"] = sum(1 for pid, t in titles.items() if t and blocked(pid))
    df.attrs["objs"] = objs
    return df


def rich_text(rt):
    """사람 멘션은 @멤버로 바꾼다"""
    return "".join("@멤버" if t.get("type") == "mention" and t["mention"].get("type") == "user"
                   else t.get("plain_text", "") for t in rt or [])


def block_texts(get, block_id, depth=0):
    """블록 트리의 텍스트를 모은다. 하위 페이지와 DB는 따라가지 않는다."""
    out, cursor = [], None
    while True:
        res = get(f"/blocks/{block_id}/children?page_size=100" + (f"&start_cursor={cursor}" if cursor else ""))
        for b in res["results"]:
            data = b.get(b["type"], {})
            if b["type"] == "table_row":
                out.append(" | ".join(rich_text(c) for c in data.get("cells", [])))
            elif "rich_text" in data:
                out.append(rich_text(data["rich_text"]))
            if b.get("has_children") and b["type"] not in ("child_page", "child_database") and depth < 3:
                out += block_texts(get, b["id"], depth + 1)
        if not res.get("has_more"):
            return [t for t in out if t.strip()]
        cursor = res["next_cursor"]


def member_names():
    """카톡과 같은 이름 -> 멤버N 표를 쓴다"""
    names = {}
    p = Path("data/raw/member_map.csv")
    if p.exists():
        names.update(dict(pd.read_csv(p).values))
    for n in NAMES:
        alias = names.get(n) or f"멤버{len(set(names.values())) + 1}"
        for v in name_variants(n):
            names.setdefault(v, alias)
    return names


def mask_notion(text, names):
    """2글자 이름은 일반 낱말과 겹치기 쉬워서("지원") 호칭이 붙었거나 성과 붙어 있을 때만 바꾼다."""
    full = {n: a for n, a in names.items() if len(n) != 2}
    short = {n: a for n, a in names.items() if len(n) == 2 and re.fullmatch(r"[가-힣]{2}", n)}
    text = mask(text, full)
    for n in sorted(short, key=lambda n: -len(n)):
        # 성씨 + 이름 2글자로 된 낱말은 실명으로 본다
        text = re.sub(rf"(?<![가-힣])[{''.join(SURNAMES)}]{n}(?![가-힣])", short[n], text)
        text = re.sub(rf"{n}(?=님|씨|아\b|야\b)", short[n], text)
    return text


def fetch_pages(get, links, names):
    objs = links.attrs["objs"]
    rows = []
    for pid, title in links.itertuples(index=False, name=None):
        o = objs[pid]
        if o["object"] != "page":
            continue
        body = "\n".join(block_texts(get, pid))
        rows.append((pid, title, o.get("url"), o.get("last_edited_time", "")[:16].replace("T", " "),
                     mask_notion(body, names)))
    return pd.DataFrame(rows, columns=["page_id", "title", "url", "edited", "text"]).drop_duplicates("page_id")


def fetch_schedule(post, db_id, date_prop="날짜"):
    rows = []
    for page in paginate(post, f"/databases/{db_id}/query", {}):
        date = (page["properties"].get(date_prop) or {}).get("date")
        if not date or not date.get("start"):
            continue
        start = date["start"][:10]
        rows.append((title_of(page), start, (date.get("end") or start)[:10]))
    return pd.DataFrame(rows, columns=["name", "start", "end"]).sort_values("start")


def main():
    load_dotenv()
    post = make_post(os.environ["NOTION_TOKEN"])
    Path("data/notion").mkdir(parents=True, exist_ok=True)
    links = fetch_links(post)
    links.to_csv("data/notion/links.csv", index=False)
    msg = f"links.csv: {len(links)}개 (민감 페이지와 그 하위 {links.attrs['dropped']}개 제외)"
    pages = fetch_pages(make_get(os.environ["NOTION_TOKEN"]), links, member_names())
    pages.to_csv("data/notion/pages.csv", index=False)
    msg += f", pages.csv: 본문 있는 페이지 {(pages.text.str.len() > 0).sum()}/{len(pages)}개"
    if db := os.getenv("NOTION_SCHEDULE_DB"):
        try:
            sched = fetch_schedule(post, db, os.getenv("NOTION_DATE_PROP", "날짜"))
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            # 공유되지 않은 DB도 404로 온다
            raise SystemExit(f"{msg}\n일정 DB({db})를 찾을 수 없습니다. 노션에서 일정 DB의 ··· → 연결에 "
                             "Integration을 추가했는지, NOTION_SCHEDULE_DB가 맞는지 확인하세요. (schedule.csv는 그대로 둠)")
        sched.to_csv("data/notion/schedule.csv", index=False)
        msg += f", schedule.csv: {len(sched)}개"
    print(msg)


if __name__ == "__main__":
    main()
