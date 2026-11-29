"""실험 결과 집계 (PROJECT.md 6절 3일차). 모든 수치는 실제 실행 결과 파일에서 계산
python compare.py → results/
  classification.csv      : 규칙 / LLM / PyTorch 분류 Precision, Recall, F1, 건당 지연시간
  extraction_accuracy.csv : 추출 필드별 정확도 (정답 양성 메시지 기준)
  date_crosscheck.csv     : 추출한 마감일을 노션 일정과 대조 (일치 / 불일치 / 해당 없음)
  search.csv              : 검색 질문 15개 Top-1 / Top-3 적중
"""
import sqlite3
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from parse_kakao import bigrams

METHODS = {"rule": "규칙", "llm": "LLM zero-shot", "torch": "PyTorch (KoELECTRA-small)"}
LOG_END = "2026-10-27"  # 로그 기간 이후 일정은 대조에 쓰지 않음


def load_test():
    return pd.read_csv("data/test.csv", encoding="utf-8-sig")


def classification(test):
    rows = []
    for key, name in METHODS.items():
        p = Path(f"results/pred_{key}.csv")
        if not p.exists():
            print(f"  {p} 없음 → 건너뜀")
            continue
        m = test[["id", "is_relevant"]].merge(pd.read_csv(p), on="id")
        y, pred = m["is_relevant"], m["pred"]
        rows.append({"method": name, "n": len(m), "precision": precision_score(y, pred, zero_division=0),
                     "recall": recall_score(y, pred), "f1": f1_score(y, pred),
                     "accuracy": accuracy_score(y, pred), "latency_ms": m["latency_ms"].mean()})
    return pd.DataFrame(rows).round(3)


def norm(v):
    return None if pd.isna(v) or str(v).strip() == "" else str(v).strip()


def similar(a, b, th=0.5):
    """프로젝트명은 정답도 자유 서술이라 완전 일치 대신 2-gram 겹침으로 부분 일치를 함께 봄"""
    ga, gb = bigrams(a or ""), bigrams(b or "")
    return bool(ga and gb) and len(ga & gb) / min(len(ga), len(gb)) >= th


def extraction_accuracy(test):
    ext = pd.read_csv("results/extraction.csv", encoding="utf-8-sig")
    m = test[test["is_relevant"] == 1].merge(ext, on="id", suffixes=("_gold", "_pred"))
    rows = []
    for f in ["project_name", "file_type", "location_url", "due_date"]:
        g, p = m[f + "_gold"].map(norm), m[f + "_pred"].map(norm)
        has = g.notna()
        row = {"field": f, "n": len(m), "accuracy": (g.fillna("∅") == p.fillna("∅")).mean(),  # 둘 다 비면 정답
               "gold_filled": int(has.sum()),
               "acc_when_gold_filled": (g[has] == p[has]).mean() if has.any() else None,
               "pred_filled_when_gold_empty": int((~has & p.notna()).sum())}  # 지어낸 값 수
        if f == "project_name":
            row["partial_match"] = sum(similar(a, b) for a, b in zip(g, p)) / len(m)
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def date_crosscheck(test):
    """추출 마감일이 있는 메시지마다 이름이 비슷한 노션 일정을 찾아 종료일과 비교"""
    sched = pd.read_csv("data/notion/schedule.csv")
    sched = sched[sched["start"] <= LOG_END]
    ext = pd.read_csv("results/extraction.csv", encoding="utf-8-sig")
    m = ext[ext["due_date"].notna()].merge(test[["id", "text", "due_date", "is_relevant"]], on="id",
                                           suffixes=("", "_gold"))
    rows = []
    for r in m.itertuples():
        hay = bigrams(f"{r.text} {r.project_name or ''}")
        # 일정 이름의 2-gram 중 40% 이상이 메시지에 있으면 같은 일정을 말한다고 봄
        cand = [s for s in sched.itertuples() if bigrams(s.name) and len(bigrams(s.name) & hay) / len(bigrams(s.name)) >= 0.4]
        if not cand:
            result, event, notion = "해당 없음", None, None
        else:
            hit = [s for s in cand if s.end == r.due_date]
            s = hit[0] if hit else cand[0]
            result, event, notion = ("일치" if hit else "불일치"), s.name, s.end
        rows.append({"id": r.id, "is_relevant": r.is_relevant, "extracted_due": r.due_date, "due_src": r.due_src,
                     "gold_due": r.due_date_gold if pd.notna(r.due_date_gold) else None,
                     "notion_event": event, "notion_end": notion, "result": result})
    return pd.DataFrame(rows)


def search_eval():
    from app import search
    q = pd.read_csv("data/queries.csv", encoding="utf-8-sig")
    rows = []
    for r in q.itertuples():
        answers = {int(x) for x in str(r.answer_ids).split(";")}
        top = [d["id"] for d in search(r.query, k=3)]
        rows.append({"query": r.query, "answers": r.answer_ids, "top3": ";".join(map(str, top)),
                     "top1_hit": int(bool(top[:1]) and top[0] in answers),
                     "top3_hit": int(bool(answers & set(top)))})
    return pd.DataFrame(rows)


def save(df, name):
    df.to_csv(f"results/{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n[{name}]\n{df.to_string(index=False)}")


if __name__ == "__main__":
    test = load_test()
    save(classification(test), "classification")
    save(extraction_accuracy(test), "extraction_accuracy")
    dc = date_crosscheck(test)
    save(dc, "date_crosscheck")
    print(dc["result"].value_counts().to_string())
    s = search_eval()
    save(s, "search")
    print(f"Top-1 {s.top1_hit.mean():.3f}, Top-3 {s.top3_hit.mean():.3f} (질문 {len(s)}개)")
