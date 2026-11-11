"""마스킹 누락 회귀 방지: 개인정보가 결과에 남으면 실패. 이름·번호는 모두 가짜"""
import re
from parse_kakao import is_sensitive, mask, name_variants

NAMES = {v: "멤버1" for v in name_variants("UMC 홍길동/디자인")}
CFG = {"exclude_keywords": ["지원자", "합격자"], "keep_keywords": ["모집"]}


def test_표시이름_실명_이름2글자_모두_치환():
    out = mask("홍길동님 자료 올렸어요, 길동아 확인해줘", NAMES)
    assert "홍길동" not in out and "길동" not in out
    assert out.count("멤버1") == 2


def test_이메일_전화번호_치환():
    out = mask("메일 gildong.hong@example.com 이나 010-1234-5678로 연락", NAMES)
    assert "@example.com" not in out and "5678" not in out
    assert "[이메일]" in out and "[전화번호]" in out


def test_계좌번호_치환():
    out = mask("회비는 123-456789-01234로 보내주세요", NAMES)
    assert "456789" not in out and "[계좌]" in out


def test_학번_8자리_치환():
    out = mask("학번 20231234 입니다", NAMES)
    assert "20231234" not in out and "[학번]" in out


def test_멘션_치환():
    assert mask("@아무개 확인 부탁", NAMES) == "@멤버 확인 부탁"


def test_URL_속_숫자는_학번_계좌로_바꾸지_않음():
    url = "https://www.notion.so/1234567890abcdef1234567890abcdef?source=copy_link"
    assert mask(f"자료 {url} 확인", NAMES) == f"자료 {url} 확인"


def test_마스킹_결과에_숫자열_개인정보가_남지_않음():
    text = "홍길동 010-9876-5432 gildong@test.kr 학번 20201111 계좌 3333-01-1234567"
    out = mask(text, NAMES)
    assert not re.search(r"\d{8,}|01[0-9]-\d{3,4}-\d{4}|@\w+\.\w+", out), out


def test_민감_키워드는_제외_단_모집공고는_유지():
    msg = lambda t: {"timestamp": "2026-09-03 18:00", "text": t}
    assert is_sensitive(msg("지원자 평가 정리했어요"), [], CFG)
    assert not is_sensitive(msg("지원자 모집 공고 올렸습니다"), [], CFG)
    assert is_sensitive(msg("깃허브 아이디 알려주세요"), [], CFG)


def test_제외_시간_구간():
    ranges = [("2026-09-03 17:00", "2026-09-03 19:00")]
    assert is_sensitive({"timestamp": "2026-09-03 18:04", "text": "평범한 말"}, ranges, CFG)
    assert not is_sensitive({"timestamp": "2026-09-03 19:01", "text": "평범한 말"}, ranges, CFG)
