"""추출: 정규식과 후처리 규칙. LLM은 호출하지 않음"""
import pandas as pd
from extract import DUE_CUE, clean, regex_fields

TS = pd.Timestamp("2026-09-20 10:00")


def test_URL_뒤에_한글이_붙어도_한글에서_끊음():
    r = regex_fields("https://www.notion.so/abc?source=copy_link노션 페이지에 있어요", TS)
    assert r["location_url"] == "https://www.notion.so/abc?source=copy_link"


def test_절대_날짜_두_형식():
    assert regex_fields("10/1까지 제출", TS)["due_date"] == "2026-10-01"
    assert regex_fields("9월 11일 회의", TS)["due_date"] == "2026-09-11"


def test_URL_속_숫자는_날짜로_보지_않음():
    assert regex_fields("https://site.com/12/25/page 참고", TS)["due_date"] is None


def test_없는_날짜는_null():
    assert regex_fields("2/30까지", TS)["due_date"] is None
    assert regex_fields("13/1까지", TS)["due_date"] is None


def test_날짜가_없으면_null():
    assert regex_fields("넵 가능합니다", TS) == {"location_url": None, "due_date": None}


def test_마감_표현_판별():
    assert DUE_CUE.search("오늘까지 올려주세요")
    assert DUE_CUE.search("이번 주 일요일")
    assert not DUE_CUE.search("넵 가능합니다~!!")  # 1차 실행에서 LLM이 마감일을 지어낸 유형


def _row(**kw):
    base = {"id": 1, "timestamp": "2026-09-20 10:00", "project_name": "회의", "file_type": "회의",
            "location_url": None, "location_hint": None, "due_date": None, "key_info": None, "due_src": None}
    return {**base, **kw}


# pandas는 빈 값을 None 또는 NaN으로 담으므로 pd.isna로 비교 (CSV에는 둘 다 빈칸으로 저장)
def test_정제_빈값과_null_문자열은_빈칸():
    df = clean(pd.DataFrame([_row(project_name="null", key_info="  ")]))
    assert pd.isna(df.loc[0, "project_name"]) and pd.isna(df.loc[0, "key_info"])


def test_정제_허용되지_않은_유형은_빈칸():
    assert pd.isna(clean(pd.DataFrame([_row(file_type="회의록")])).loc[0, "file_type"])


def test_정제_LLM_마감일_범위_밖이면_빈칸():
    df = clean(pd.DataFrame([_row(due_date="2026-09-19", due_src="llm"),   # 보낸 날짜보다 과거
                             _row(due_date="2026-12-31", due_src="llm"),   # 60일 넘게 뒤
                             _row(due_date="2026-09-27", due_src="llm"),   # 정상
                             _row(due_date="9월 27일", due_src="llm")]))   # 형식 오류
    assert list(df["due_date"].fillna("")) == ["", "", "2026-09-27", ""]
    assert list(df["due_src"].fillna("")) == ["", "", "llm", ""]
