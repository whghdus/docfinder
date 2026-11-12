"""전체 카톡 → 검색 색인 (app.py load가 읽음)
python index_all.py

지금까지 검색 DB는 정답을 단 test 98건 중 양성 57건뿐이었음 → 실제로 쓰려면 대화 전체가 필요
1) 규칙 분류기(classify.rule_predict, test F1 0.745)로 마스킹된 카톡 전체에서 자료 공유 메시지 고르기
2) 필드 추출: test 98건은 results/extraction.csv를 재사용, 나머지만 extract.py로 새로 추출
3) LLM 보강 (앞뒤 대화를 같이 줌)
   - keywords: 검색용 핵심어. "넵", "감사합니다" 같은 말은 빠지므로 검색에 덜 걸림
   - link_purpose: 링크가 있으면 무슨 자료인지 한 줄 ("https://discord.gg/..." 한 줄짜리 메시지도 찾게)
→ results/index_all.csv (실제 URL 포함, 커밋 금지)

* LLM에는 마스킹된 텍스트만 들어감. .env 제공자가 로컬 ollama면 PC 밖으로 안 나감
* LLM 결과는 results/index_cache.jsonl에 한 건씩 저장 → 중간에 끊겨도 이어서 실행
"""
import json, sys, time
from pathlib import Path
import pandas as pd
from classify import rule_predict
from parse_kakao import URL

CACHE = Path("results/index_cache.jsonl")
OUT = "results/index_all.csv"

PROMPT = """대학 동아리 운영진 단톡방의 메시지 하나와 그 앞뒤 대화입니다.
가운데 [대상] 메시지를 나중에 검색으로 다시 찾을 수 있게 정보를 JSON 하나로만 답하세요.

- keywords: 이 메시지를 찾을 때 사람이 칠 만한 핵심어 3~6개 (명사 위주, 예: ["디스코드", "초대 링크", "서버"])
- link_purpose: [대상]에 링크가 있으면 그 링크가 무슨 자료인지 한 문장 (앞뒤 대화로 판단), 링크가 없으면 null

규칙: 대화에 없는 내용은 지어내지 마세요. 인사·대답("넵", "감사합니다")은 핵심어에 넣지 마세요.
형식: {{"keywords": [...], "link_purpose": ...}}

앞 대화:
{before}

[대상] {target}

뒤 대화:
{after}"""


def context(df, i, n_before=5, n_after=3, minutes=30):
    """같은 대화 흐름(30분 이내)의 앞 5건, 뒤 3건. 너무 길면 한 건당 100자로 자름"""
    t = pd.Timestamp(df.at[i, "timestamp"])

    def lines(rows):
        rows = rows[(pd.to_datetime(rows["timestamp"]) - t).abs() <= pd.Timedelta(minutes=minutes)]
        return "\n".join(f"{r.sender}: {r.text[:100]}" for r in rows.itertuples()) or "(없음)"
    return lines(df.iloc[max(0, i - n_before):i]), lines(df.iloc[i + 1:i + 1 + n_after])


def enrich(df, i):
    from llm import ask
    before, after = context(df, i)
    reply = ask(PROMPT.format(before=before, after=after, target=df.at[i, "text"]))
    try:
        out = json.loads(reply[reply.find("{"): reply.rfind("}") + 1])
    except json.JSONDecodeError:
        return {"keywords": None, "link_purpose": None, "ok": False}
    kw = out.get("keywords")
    lp = out.get("link_purpose") if URL.search(df.at[i, "text"]) else None  # 링크 없는데 지어낸 목적은 버림
    return {"keywords": " ".join(map(str, kw)) if isinstance(kw, list) else None,
            "link_purpose": lp if isinstance(lp, str) and lp.strip().lower() not in ("", "null") else None,
            "ok": True}


def load_cache():
    if not CACHE.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines())}


def main():
    kakao = pd.read_csv("data/masked/kakao.csv")  # id, timestamp, sender(멤버N), text
    kakao["pred"] = rule_predict(kakao["text"].tolist())
    picked = kakao[kakao["pred"] == 1]
    print(f"규칙 분류: {len(kakao)}건 중 {len(picked)}건 자료 공유로 판단")

    # 2) 추출: test에서 이미 뽑은 건 재사용
    done = pd.read_csv("results/extraction.csv", encoding="utf-8-sig")
    done = done[done["id"].isin(picked["id"])]
    new = picked[~picked["id"].isin(done["id"])]
    print(f"추출 재사용 {len(done)}건, 새로 추출 {len(new)}건 (건당 약 13초)")
    if len(new):
        from extract import extract
        done = pd.concat([done, extract(new[["id", "timestamp", "text"]])])

    # 3) LLM 보강 (캐시)
    cache = load_cache()
    pos = {pid: i for i, pid in enumerate(kakao["id"])}  # 앞뒤 대화는 전체 대화에서 찾음
    todo = [pid for pid in picked["id"] if pid not in cache]
    print(f"핵심어/링크 목적: 캐시 {len(picked) - len(todo)}건, 새로 {len(todo)}건")
    with open(CACHE, "a", encoding="utf-8") as f:
        for n, pid in enumerate(todo, 1):
            t0 = time.perf_counter()
            r = {"id": int(pid), **enrich(kakao, pos[pid]), "latency_s": 0}
            r["latency_s"] = round(time.perf_counter() - t0, 2)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            cache[pid] = r
            print(f"\r{n}/{len(todo)}", end="", file=sys.stderr)
    print(file=sys.stderr)

    extra = pd.DataFrame([cache[pid] for pid in picked["id"]])[["id", "keywords", "link_purpose", "ok"]]
    out = (done.drop(columns=["llm_ok", "latency_s"], errors="ignore")
           .merge(picked[["id", "text"]], on="id").merge(extra, on="id").sort_values("id"))
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(out)}건 → {OUT} | 핵심어 JSON 오류 {(~out.ok).sum()}건 | "
          f"링크 있음 {out.location_url.notna().sum()}건 중 링크 목적 {out.link_purpose.notna().sum()}건")


if __name__ == "__main__":
    main()
