"""대화 전체 색인

python index_all.py           data/masked/kakao.csv -> results/index_all.csv
python index_all.py discord   data/masked/discord.csv -> results/index_discord.csv

1. 분류: 규칙 또는 LLM이 자료 공유라고 하면 고른다. LLM은 규칙이 놓친 10자 이상 메시지만 본다.
2. 추출: results/extraction.csv에 있으면 재사용하고 나머지만 새로 추출한다.
3. 보강: 앞뒤 대화를 같이 넣고 검색 핵심어와 링크 목적을 뽑는다.

LLM 결과는 캐시 파일에 한 건씩 쓰므로 중간에 멈춰도 이어서 실행된다.
"""
import json, sys, time
from pathlib import Path
import pandas as pd
from classify import rule_predict
from parse_kakao import URL

# 입력, 출력, 보강 캐시, 분류 캐시
SOURCES = {
    "kakao": ("data/masked/kakao.csv", "results/index_all.csv",
              Path("results/index_cache.jsonl"), Path("results/clf_cache.jsonl")),
    "discord": ("data/masked/discord.csv", "results/index_discord.csv",
                Path("results/index_cache_discord.jsonl"), Path("results/clf_cache_discord.jsonl")),
}

PROMPT = """대학 동아리 운영진 대화방(카톡 또는 디스코드)의 메시지 하나와 그 앞뒤 대화입니다.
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
    """30분 이내의 앞 5건, 뒤 3건 (각 100자까지)"""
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
    lp = out.get("link_purpose") if URL.search(df.at[i, "text"]) else None
    return {"keywords": " ".join(map(str, kw)) if isinstance(kw, list) else None,
            "link_purpose": lp if isinstance(lp, str) and lp.strip().lower() not in ("", "null") else None,
            "ok": True}


def read_jsonl(path):
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def classify_all(msgs, clf_cache):
    from classify import llm_predict_one
    rule = pd.Series(rule_predict(msgs["text"].tolist()), index=msgs.index)
    cache = {i: r["pred"] for i, r in read_jsonl(clf_cache).items()}
    todo = msgs[(rule == 0) & (msgs["text"].str.len() >= 10) & ~msgs["id"].isin(cache)]
    print(f"규칙 양성 {int(rule.sum())}건, LLM으로 다시 볼 메시지 {len(todo)}건 (캐시 {len(cache)}건, 건당 약 4초)")
    with open(clf_cache, "a", encoding="utf-8") as f:
        for n, r in enumerate(todo.itertuples(), 1):
            cache[r.id] = llm_predict_one(r.text)
            f.write(json.dumps({"id": int(r.id), "pred": cache[r.id]}) + "\n")
            f.flush()
            print(f"\r분류 {n}/{len(todo)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    llm = msgs["id"].map(cache).fillna(0).astype(int)
    print(f"LLM이 추가로 고른 메시지 {int(((rule == 0) & (llm == 1)).sum())}건")
    return (rule == 1) | (llm == 1)


def reuse_extraction(picked, out_path, source):
    """이전 색인 결과와 test 추출 결과에 있는 메시지는 다시 추출하지 않는다."""
    frames = []
    if Path(out_path).exists():
        frames.append(pd.read_csv(out_path, encoding="utf-8-sig"))
    if source == "kakao" and Path("results/extraction.csv").exists():
        frames.append(pd.read_csv("results/extraction.csv", encoding="utf-8-sig"))
    if not frames:
        return pd.DataFrame(columns=["id"])
    done = pd.concat(frames).drop_duplicates("id")
    keep = ["id", "timestamp", "project_name", "file_type", "location_url", "location_hint", "due_date",
            "key_info", "due_src"]
    return done[done["id"].isin(picked["id"])].reindex(columns=keep)


def main(source="kakao"):
    src, out_path, cache_path, clf_path = SOURCES[source]
    msgs = pd.read_csv(src)
    picked = msgs[classify_all(msgs, clf_path)]
    print(f"분류: {len(msgs)}건 중 {len(picked)}건 자료 공유로 판단")

    done = reuse_extraction(picked, out_path, source)
    new = picked[~picked["id"].isin(done["id"])]
    print(f"추출 재사용 {len(done)}건, 새로 추출 {len(new)}건 (건당 약 13초)")
    if len(new):
        from extract import extract
        done = pd.concat([done, extract(new[["id", "timestamp", "text"]])])

    cache = read_jsonl(cache_path)
    pos = {pid: i for i, pid in enumerate(msgs["id"])}
    todo = [pid for pid in picked["id"] if pid not in cache]
    print(f"핵심어/링크 목적: 캐시 {len(picked) - len(todo)}건, 새로 {len(todo)}건")
    with open(cache_path, "a", encoding="utf-8") as f:
        for n, pid in enumerate(todo, 1):
            t0 = time.perf_counter()
            r = {"id": int(pid), **enrich(msgs, pos[pid]), "latency_s": 0}
            r["latency_s"] = round(time.perf_counter() - t0, 2)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            cache[pid] = r
            print(f"\r{n}/{len(todo)}", end="", file=sys.stderr)
    print(file=sys.stderr)

    extra = pd.DataFrame([cache[pid] for pid in picked["id"]])[["id", "keywords", "link_purpose", "ok"]]
    passthrough = [c for c in ("text", "channel", "message_url") if c in picked]
    out = (done.drop(columns=["llm_ok", "latency_s"], errors="ignore")
           .merge(picked[["id", *passthrough]], on="id").merge(extra, on="id").sort_values("id"))
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"{len(out)}건 → {out_path} | 핵심어 JSON 오류 {(~out.ok).sum()}건 | "
          f"링크 있음 {out.location_url.notna().sum()}건 중 링크 목적 {out.link_purpose.notna().sum()}건")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "kakao")
