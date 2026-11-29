"""디스코드 동기화: 가짜 API 응답으로 테스트 (토큰·네트워크 불필요). 이름은 모두 가짜"""
import discord_sync
from discord_sync import ID_BASE, build, fetch_channel, message_text

CHANNEL = {"id": "900", "guild_id": "800", "name": "운영진"}


def msg(mid, content, name="홍길동", ts="2026-09-01T01:00:00+00:00", **extra):
    return {"id": str(mid), "type": 0, "content": content, "timestamp": ts,
            "author": {"username": name.lower(), "global_name": name}, "attachments": [], **extra}


def test_100개씩_before로_끝까지_받고_오래된_순으로_정렬():
    pages = {"/channels/900": CHANNEL,
             "/channels/900/messages?limit=100": [msg(300 - i, f"m{300 - i}") for i in range(100)],
             "/channels/900/messages?limit=100&before=201": [msg(200, "m200"), msg(199, "m199")]}
    info, msgs = fetch_channel(lambda path: pages[path], "900")
    assert info["name"] == "운영진"
    assert [m["id"] for m in msgs[:2]] == ["199", "200"] and msgs[-1]["id"] == "300"


def test_멘션은_멤버로_첨부파일은_URL로():
    m = msg(1, "<@123> <@!456> 회의록 확인 <#789> <:ok:111>",
            attachments=[{"url": "https://cdn.discordapp.com/attachments/1/2/회의록.pdf"}])
    assert message_text(m) == "@멤버 @멤버 회의록 확인 #채널 :ok:\nhttps://cdn.discordapp.com/attachments/1/2/회의록.pdf"


def test_마스킹_민감메시지_제외_id와_원문링크(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # 대응표·설정 파일이 없는 빈 폴더
    msgs = [msg(1, "김철수님 노션에 회의록 올렸어요 010-1234-5678", name="홍길동"),
            msg(2, "지원자 평가 정리했습니다", name="김철수", ts="2026-09-01T02:00:00+00:00"),
            msg(3, "", name="홍길동"),                                 # 빈 메시지
            {**msg(4, "홍길동 님이 서버에 들어왔습니다"), "type": 7}]  # 입장 알림
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "filter_config.json").write_text(
        '{"exclude_keywords": ["지원자"], "keep_keywords": []}', encoding="utf-8")
    df, dropped = build([(CHANNEL, msgs)])
    assert dropped == 1 and len(df) == 1
    row = df.iloc[0]
    assert row["id"] == ID_BASE and row["sender"] == "멤버1" and row["timestamp"] == "2026-09-01 10:00"
    assert row["text"] == "멤버2님 노션에 회의록 올렸어요 [전화번호]"
    assert row["message_url"] == "https://discord.com/channels/800/900/1"


def test_카톡_대응표가_있으면_같은_멤버번호(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "member_map.csv").write_text("name,alias\n홍길동,멤버7\n길동,멤버7\n", encoding="utf-8")
    df, _ = build([(CHANNEL, [msg(1, "공지 확인 부탁드려요", name="홍길동")])])
    assert df.iloc[0]["sender"] == "멤버7"


def test_요청_한도_429면_기다렸다_다시(monkeypatch):
    import io, urllib.error
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "rate", {}, io.BytesIO(b'{"retry_after": 0}'))
        return io.BytesIO(b'{"ok": true}')
    monkeypatch.setattr(discord_sync.urllib.request, "urlopen", fake_urlopen)
    assert discord_sync.make_get("t")("/channels/1") == {"ok": True}
    assert len(calls) == 2
