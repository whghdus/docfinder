"""디스코드 채널 메시지 동기화 (봇 API)

python discord_sync.py   -> data/masked/discord.csv (id, timestamp, sender, text, channel, message_url)

.env
  DISCORD_BOT_TOKEN     봇 토큰 (Developer Portal -> Bot)
  DISCORD_CHANNEL_IDS   읽을 채널 ID, 쉼표로 구분

봇에 Message Content Intent를 켜고 서버에 초대해야 본문이 보인다.
카톡과 같은 규칙으로 마스킹하고 민감 키워드가 있는 메시지는 뺀다. 원본은 저장하지 않는다.
"""
import json, os, re, sys, time, urllib.error, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from parse_kakao import is_sensitive, mask, name_variants

API = "https://discord.com/api/v10"
KST = timezone(timedelta(hours=9))
ID_BASE = 1_000_000  # 카톡 id와 겹치지 않게. 스노플레이크는 JS 숫자 범위를 넘어서 id로 쓰지 않는다
MENTION = re.compile(r"<@!?\d+>|<@&\d+>")
CHANNEL_MENTION = re.compile(r"<#\d+>")
CUSTOM_EMOJI = re.compile(r"<a?:(\w+):\d+>")


def make_get(token):
    def get(path):
        req = urllib.request.Request(f"{API}{path}", headers={
            "Authorization": f"Bot {token}", "User-Agent": "DiscordBot (docfinder, 0.1)"})
        for _ in range(5):
            try:
                return json.load(urllib.request.urlopen(req, timeout=30))
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    raise
                time.sleep(float(json.load(e).get("retry_after", 1)))
        raise RuntimeError("디스코드 API 요청 한도 초과")
    return get


def fetch_channel(get, channel_id):
    """채널 이름과 전체 메시지 (오래된 것부터)"""
    info = get(f"/channels/{channel_id}")
    msgs, before = [], None
    while True:
        page = get(f"/channels/{channel_id}/messages?limit=100" + (f"&before={before}" if before else ""))
        msgs += page
        if len(page) < 100:
            break
        before = page[-1]["id"]
    return info, msgs[::-1]


def sender_names(author):
    return [n for n in (author.get("global_name"), author.get("username")) if n]


def message_text(m):
    """본문 + 첨부 파일 URL. 멘션은 이름이 드러나므로 @멤버로 바꾼다."""
    text = MENTION.sub("@멤버", m.get("content", ""))
    text = CHANNEL_MENTION.sub("#채널", text)
    text = CUSTOM_EMOJI.sub(r":\1:", text)
    urls = [a["url"] for a in m.get("attachments", [])]
    return "\n".join([text.strip(), *urls]).strip()


def load_names(authors):
    """카톡 대응표를 이어서 쓰고, 디스코드에만 있는 사람은 다음 번호를 준다."""
    names = {}
    p = Path("data/raw/member_map.csv")
    if p.exists():
        names.update(dict(pd.read_csv(p).values))
    extra = Path("data/names.txt")
    if extra.exists():
        authors = authors + [[l.strip()] for l in extra.read_text(encoding="utf-8").splitlines()
                             if l.strip() and not l.startswith("#")]
    for aliases in authors:
        known = next((names[v] for a in aliases for v in name_variants(a) if v in names), None)
        alias = known or f"멤버{len(set(names.values())) + 1}"
        for a in aliases:
            for v in name_variants(a):
                names.setdefault(v, alias)
    return names


def build(channels):
    """[(채널 정보, 메시지 목록)] -> 마스킹된 DataFrame"""
    rows, authors = [], []
    for info, msgs in channels:
        for m in msgs:
            if m.get("type", 0) not in (0, 19):  # 일반 메시지와 답장만
                continue
            authors.append(sender_names(m["author"]))
            text = message_text(m)
            if not text:
                continue
            ts = datetime.fromisoformat(m["timestamp"]).astimezone(KST).strftime("%Y-%m-%d %H:%M")
            rows.append({"timestamp": ts, "author": sender_names(m["author"]), "text": text,
                         "channel": info.get("name", ""),
                         "message_url": f"https://discord.com/channels/{info.get('guild_id')}/{info['id']}/{m['id']}"})
    names = load_names(authors)
    cfg_path = Path("data/filter_config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else \
        {"exclude_keywords": [], "keep_keywords": []}
    kept = [r for r in rows if not is_sensitive(r, [], cfg)]
    out = pd.DataFrame([{**r, "sender": names.get(r["author"][0], "멤버?"), "text": mask(r["text"], names)}
                        for r in kept], columns=["timestamp", "author", "text", "channel", "message_url", "sender"])
    out = out.sort_values("timestamp", kind="stable").reset_index(drop=True)
    out.insert(0, "id", ID_BASE + out.index)
    return out[["id", "timestamp", "sender", "text", "channel", "message_url"]], len(rows) - len(kept)


def main():
    load_dotenv()
    token, ids = os.getenv("DISCORD_BOT_TOKEN"), os.getenv("DISCORD_CHANNEL_IDS", "")
    if not token or not ids.strip():
        sys.exit(".env에 DISCORD_BOT_TOKEN과 DISCORD_CHANNEL_IDS를 넣어 주세요.")
    get = make_get(token)
    channels = []
    for cid in [c.strip() for c in ids.split(",") if c.strip()]:
        try:
            channels.append(fetch_channel(get, cid))
        except urllib.error.HTTPError as e:
            hint = {401: "토큰이 잘못됐습니다", 403: "봇에게 이 채널을 볼 권한이 없습니다",
                    404: "채널 ID가 틀렸거나 봇이 서버에 없습니다"}.get(e.code, "")
            sys.exit(f"채널 {cid}: HTTP {e.code} {hint}")
    df, dropped = build(channels)
    Path("data/masked").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/masked/discord.csv", index=False)
    empty = sum(1 for _, msgs in channels for m in msgs if not m.get("content") and not m.get("attachments"))
    print(f"채널 {len(channels)}개, 메시지 {len(df)}건 → data/masked/discord.csv (민감 키워드로 제외 {dropped}건)")
    if empty and empty == sum(len(m) for _, m in channels):
        print("본문이 모두 비어 있습니다. 봇 설정에서 Message Content Intent를 켰는지 확인하세요.")


if __name__ == "__main__":
    main()
