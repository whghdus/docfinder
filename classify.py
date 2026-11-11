"""자료 공유 메시지 분류기 3종 (PROJECT.md 6절 3일차)
python classify.py rule        : ① 규칙(키워드/정규식)
python classify.py llm         : ② LLM zero-shot (.env의 제공자, 기본 로컬 ollama)
python classify.py torch       : ③ KoELECTRA-small 파인튜닝 (PyTorch 학습 루프 직접 작성)
python classify.py experiments : ③의 개선 실험 2가지 → results/experiments.csv
결과: results/pred_<방법>.csv (id, pred, latency_ms). 점수 계산은 compare.py

* 학습은 train(합성 340건)으로만, test(실제 98건)는 마지막 평가에만 씀
"""
import random, re, sys, time
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

TEST, TRAIN = "data/test.csv", "data/train.csv"


def load(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def save_pred(name, ids, preds, latency_ms):
    pd.DataFrame({"id": ids, "pred": preds, "latency_ms": np.round(latency_ms, 2)}).to_csv(
        f"results/pred_{name}.csv", index=False)
    print(f"results/pred_{name}.csv 저장 (양성 예측 {int(np.sum(preds))}/{len(preds)})")


# ── ① 규칙 ────────────────────────────────────────────────────────────
# 자료 위치(링크·노션), 마감, 공지·투표처럼 "할 일/자료"를 알리는 표현이 있으면 1
RULE = re.compile(r"https?://|노션|링크|공지|투표|설문|마감|까지|제출|올려|폼|확인해|부탁")


def rule_predict(texts):
    return [int(bool(RULE.search(t))) for t in texts]


# ── ② LLM zero-shot ──────────────────────────────────────────────────
LLM_PROMPT = """대학 동아리 운영진 단톡방 메시지입니다.
이 메시지가 운영진이 나중에 다시 찾아볼 정보(자료 링크·위치, 공지, 일정·마감, 해야 할 일 안내, 투표·설문)를 담고 있으면 1,
잡담·짧은 대답·감정 표현이면 0입니다. 숫자 하나(0 또는 1)로만 답하세요.

메시지:
{text}"""


def llm_predict_one(text):
    from llm import ask
    reply = ask(LLM_PROMPT.format(text=text))
    m = re.search(r"[01]", reply)
    return int(m[0]) if m else 0  # 형식 오류는 0 (건수는 따로 세지 않음: ollama 응답은 거의 항상 숫자)


# ── ③ PyTorch 파인튜닝 ────────────────────────────────────────────────
# [하는 일 요약]
# 1. 사전학습된 한국어 모델(KoELECTRA-small, 1,400만 파라미터) 위에 2분류 출력층을 얹는다
# 2. 합성 train 문장을 토큰 id로 바꿔 DataLoader로 작은 배치(16개)씩 넣는다
# 3. 배치마다: 순전파 → 교차 엔트로피 손실 → 역전파(loss.backward) → AdamW로 가중치 갱신
# 4. 에폭이 끝날 때마다 train에서 떼어 둔 검증 세트(15%)로 F1을 재고, 가장 좋은 에폭의 가중치를 남긴다
# 5. 학습이 끝난 모델로 실제 카톡 test를 한 번만 예측한다 (test는 학습·선택에 쓰지 않음)
MODEL = "monologg/koelectra-small-v3-discriminator"


def set_seed(seed):
    """재실행해도 같은 결과가 나오도록 난수 고정"""
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def encode(tok, texts, max_len):
    # CPU에서 돌리기 위해 짧은 max_length. 넘치는 부분은 자름
    return tok(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")


def predict_torch(model, tok, texts, max_len=128, batch=32):
    import torch
    model.eval()
    preds = []
    with torch.no_grad():  # 평가 때는 기울기 계산을 끔 (메모리·속도)
        for i in range(0, len(texts), batch):
            enc = encode(tok, texts[i:i + batch], max_len)
            preds += model(**enc).logits.argmax(-1).tolist()
    return preds


def train_torch(train_df, lr=5e-5, epochs=4, batch=16, max_len=128, seed=42, verbose=True):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)

    # train에서 15%를 검증용으로 떼어 에폭 선택에 씀 (라벨 비율 유지)
    val = train_df.groupby("is_relevant", group_keys=False).sample(frac=0.15, random_state=seed)
    tr = train_df.drop(val.index)
    enc = encode(tok, tr["text"], max_len)
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(tr["is_relevant"].values))
    loader = DataLoader(ds, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_f1, best_state = -1, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids, mask, y in loader:
            optimizer.zero_grad()                          # 이전 배치의 기울기 초기화
            logits = model(input_ids=ids, attention_mask=mask).logits  # 순전파
            loss = loss_fn(logits, y)                      # 정답과 비교해 손실 계산
            loss.backward()                                # 역전파: 각 가중치의 기울기 계산
            optimizer.step()                               # 기울기 방향으로 가중치 갱신
            total += loss.item() * len(y)
        val_f1 = f1_score(val["is_relevant"], predict_torch(model, tok, list(val["text"]), max_len))
        if verbose:
            print(f"  epoch {epoch}: train loss {total / len(tr):.4f}, val F1 {val_f1:.3f}")
        if val_f1 > best_f1:  # 검증 F1이 가장 좋은 에폭의 가중치를 보관
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tok, best_f1


def run_torch():
    test, train = load(TEST), load(TRAIN)
    t0 = time.perf_counter()
    model, tok, val_f1 = train_torch(train)
    print(f"학습 {time.perf_counter() - t0:.0f}초, 최고 val F1 {val_f1:.3f}")
    t0 = time.perf_counter()
    preds = predict_torch(model, tok, list(test["text"]))
    ms = (time.perf_counter() - t0) * 1000 / len(test)  # 배치 예측 시간을 건당으로 나눔
    save_pred("torch", test["id"], preds, [ms] * len(test))


def run_experiments():
    """개선 실험 2가지. 다른 조건은 기본값(lr 5e-5, 4에폭, 전체 train) 그대로"""
    test, train = load(TEST), load(TRAIN)
    small = train.groupby("is_relevant", group_keys=False).sample(n=50, random_state=42)  # 100건, 라벨 반반
    conds = [("학습 데이터 크기", "100건", dict(train_df=small)),
             ("학습 데이터 크기", "340건(전체)", dict(train_df=train)),
             ("학습률", "2e-5", dict(train_df=train, lr=2e-5)),
             ("학습률", "5e-5", dict(train_df=train, lr=5e-5)),
             ("학습률", "1e-4", dict(train_df=train, lr=1e-4))]
    rows = []
    for exp, cond, kw in conds:
        print(f"[{exp}] {cond}")
        model, tok, val_f1 = train_torch(verbose=False, **kw)
        preds = predict_torch(model, tok, list(test["text"]))
        y = test["is_relevant"]
        from sklearn.metrics import precision_score, recall_score
        rows.append({"experiment": exp, "condition": cond, "val_f1": round(val_f1, 3),
                     "test_precision": round(precision_score(y, preds, zero_division=0), 3),
                     "test_recall": round(recall_score(y, preds), 3), "test_f1": round(f1_score(y, preds), 3)})
        print(f"  val F1 {val_f1:.3f} → test F1 {rows[-1]['test_f1']}")
    pd.DataFrame(rows).to_csv("results/experiments.csv", index=False, encoding="utf-8-sig")
    print("results/experiments.csv 저장")


def run_simple(name, fn):
    test = load(TEST)
    preds, ms = [], []
    for i, t in enumerate(test["text"], 1):
        t0 = time.perf_counter()
        preds.append(fn(t))
        ms.append((time.perf_counter() - t0) * 1000)
        print(f"\r{i}/{len(test)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    save_pred(name, test["id"], preds, ms)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "rule":
        run_simple("rule", lambda t: rule_predict([t])[0])
    elif cmd == "llm":
        run_simple("llm", llm_predict_one)
    elif cmd == "torch":
        run_torch()
    elif cmd == "experiments":
        run_experiments()
