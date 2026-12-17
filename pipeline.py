"""Build the index, compare retrievers, train the guardrail and write reports."""
import json
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.rag.answer import FEATURES, best_sentence, contains_answer, guard_features
from src.rag.assistant import Guard, RAGAssistant
from src.rag.data import load_squad, split_by_article
from src.rag.retrieval import BM25Retriever, HybridRetriever, LSARetriever, TfidfRetriever, top_k


def retrieval_metrics(score_mat, gold_idx, ks=(1, 3, 5, 10)):
    ranked = top_k(score_mat, 10)
    hit = ranked == gold_idx[:, None]
    out = {f"recall@{k}": hit[:, :k].any(axis=1).mean() for k in ks}
    pos = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, np.inf)
    out["mrr@10"] = np.mean(1.0 / pos)
    return out


def answer_rows(assistant, questions, bm25_s, dense_s, fused_s):
    ranked = top_k(fused_s, assistant.k)
    texts = assistant.passages
    rows = []
    for i, q in enumerate(questions.itertuples()):
        rows_p = texts.iloc[ranked[i]]
        passages = list(zip(rows_p["pid"], rows_p["title"], rows_p["text"]))
        best = best_sentence(q.question, passages, assistant.idf)
        feats = guard_features(q.question, bm25_s[i], dense_s[i], passages, assistant.idf, best)
        correct = bool(q.answerable and contains_answer(best["sentence"], q.answers))
        in_context = bool(q.answerable and any(contains_answer(p[2], q.answers) for p in passages))
        rows.append({"qid": q.qid, "question": q.question, "answerable": q.answerable,
                     "gold_pid": q.pid, "answer_pid": best["pid"], "sentence": best["sentence"],
                     "title": best["title"], "correct": correct, "in_context": in_context, **feats})
    return pd.DataFrame(rows)


def outcome(df, conf, thr):
    answered = conf >= thr
    right = (answered & df["correct"].values) | (~answered & ~df["answerable"].values)
    ans = df["answerable"].values
    return {
        "threshold": round(float(thr), 3),
        "overall_accuracy": right.mean(),
        "answered_rate": answered.mean(),
        "accuracy_when_answered": df["correct"].values[answered].mean() if answered.any() else np.nan,
        "answerable_answered_correctly": (answered & df["correct"].values)[ans].mean(),
        "unanswerable_declined": (~answered)[~ans].mean(),
    }


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    passages, questions = load_squad(cfg["data"]["path"], cfg["data"]["url"])
    tune, test = split_by_article(questions, cfg["data"]["tune_articles"], cfg["data"]["random_state"])
    pid_index = {p: i for i, p in enumerate(passages["pid"])}
    print(f"{len(passages)} passages, {len(questions)} questions "
          f"(tune {len(tune)}, test {len(test)}; {(~questions.answerable).mean():.0%} unanswerable)")

    assistant = RAGAssistant(passages, cfg)
    texts = passages["text"].tolist()
    tfidf = TfidfRetriever().fit(texts)
    methods = {
        "BM25": assistant.bm25,
        "TF-IDF": tfidf,
        "Dense (LSA)": assistant.dense,
        "Hybrid RRF (BM25 + Dense)": HybridRetriever([assistant.bm25, assistant.dense],
                                                     k=cfg["retrieval"]["rrf_k"]),
        "Hybrid weighted (BM25 + 0.1 Dense)": assistant.hybrid,
    }

    # 1. Retrieval comparison on answerable questions
    rows = []
    for split_name, split in [("tune", tune), ("test", test)]:
        qa = split[split.answerable]
        gold = qa["pid"].map(pid_index).values
        for name, m in methods.items():
            t0 = time.perf_counter()
            s = m.scores(qa["question"].tolist())
            ms = (time.perf_counter() - t0) / len(qa) * 1000  # batched
            rows.append({"split": split_name, "method": name, **retrieval_metrics(s, gold),
                         "ms_per_query": ms})
    comp = pd.DataFrame(rows).round(4)
    comp.to_csv("reports/retrieval_comparison.csv", index=False)
    print(comp[comp.split == "test"].drop(columns="split").to_string(index=False))

    # 2. Answers and guardrail features for every question
    def run(split):
        qs = split["question"].tolist()
        b, d = assistant.bm25.scores(qs), assistant.dense.scores(qs)
        ranking = b if assistant.method == "bm25" else assistant.hybrid.scores(qs)
        return answer_rows(assistant, split, b, d, ranking)

    tune_df, test_df = run(tune), run(test)

    # 3. Guardrail: predict "this answer is right", trained on tune articles only
    scaler = StandardScaler().fit(tune_df[FEATURES])
    clf = LogisticRegression(max_iter=1000).fit(scaler.transform(tune_df[FEATURES]), tune_df["correct"])
    conf_tune = clf.predict_proba(scaler.transform(tune_df[FEATURES]))[:, 1]
    conf_test = clf.predict_proba(scaler.transform(test_df[FEATURES]))[:, 1]
    grid = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    best_thr = max(grid, key=lambda t: outcome(tune_df, conf_tune, t)["overall_accuracy"])
    guard = Guard(scaler.mean_.tolist(), scaler.scale_.tolist(), clf.coef_[0].tolist(),
                  clf.intercept_[0], best_thr)
    json.dump(guard.__dict__ | {"mean": guard.mean.tolist(), "scale": guard.scale.tolist(),
                                "coef": guard.coef.tolist()},
              open("reports/guard.json", "w"), indent=2)

    # Simple baseline guard: threshold on the top BM25 score only
    b_tune, b_test = tune_df["bm25_top1"].values, test_df["bm25_top1"].values
    b_grid = np.quantile(b_tune, np.linspace(0, 1, 101))
    b_thr = max(b_grid, key=lambda t: outcome(tune_df, b_tune, t)["overall_accuracy"])

    strategies = pd.DataFrame([
        {"strategy": "Always answer", **outcome(test_df, np.ones(len(test_df)), 0.5)},
        {"strategy": "Guard on BM25 score only", **outcome(test_df, b_test, b_thr)},
        {"strategy": "Learned guardrail", **outcome(test_df, conf_test, best_thr)},
    ]).round(4)
    strategies.to_csv("reports/guardrail_comparison.csv", index=False)
    print(strategies.to_string(index=False))

    curve = pd.DataFrame([outcome(test_df, conf_test, t) for t in np.round(np.arange(0.05, 0.96, 0.05), 2)]).round(4)
    curve.to_csv("reports/coverage_accuracy_curve.csv", index=False)

    coefs = pd.DataFrame({"feature": FEATURES, "weight": clf.coef_[0]}).sort_values(
        "weight", key=abs, ascending=False).round(4)
    coefs.to_csv("reports/guard_feature_weights.csv", index=False)

    ans_test = test_df[test_df.answerable]
    metrics = {
        "passages": len(passages), "questions": len(questions),
        "tune_questions": len(tune), "test_questions": len(test),
        "unanswerable_share": round(float((~questions.answerable).mean()), 4),
        "best_retriever_on_tune": comp[comp.split == "tune"].sort_values("mrr@10").iloc[-1]["method"],
        "retriever_used": assistant.method,
        "bm25_test": comp[(comp.split == "test") & (comp.method == "BM25")]
        .iloc[0].drop(["split", "method"]).to_dict(),
        "answer_in_top3_context": round(float(ans_test["in_context"].mean()), 4),
        "answer_sentence_correct": round(float(ans_test["correct"].mean()), 4),
        "guard_auc_answerable_vs_not": round(float(roc_auc_score(test_df["answerable"], conf_test)), 4),
        "guard_auc_correct_vs_not": round(float(roc_auc_score(test_df["correct"], conf_test)), 4),
        "guard_threshold": float(best_thr),
        "learned_guard": strategies.iloc[2].drop("strategy").to_dict(),
        "always_answer": strategies.iloc[0].drop("strategy").to_dict(),
    }
    json.dump(metrics, open("reports/metrics.json", "w"), indent=2, default=float)
    print(json.dumps(metrics, indent=2, default=float))

    # 4. Example answers through the real assistant
    assistant.guard = guard
    picks = pd.concat([
        test_df[test_df.correct].sample(3, random_state=1),
        test_df[~test_df.answerable].sample(2, random_state=2),
        test_df[test_df.answerable & ~test_df.correct].sample(1, random_state=3),
    ])
    lines = ["# Example answers (test articles)\n"]
    for r in picks.itertuples():
        res = assistant.ask(r.question)
        gold = questions.set_index("qid").loc[r.qid, "answers"]
        lines += [f"**Q:** {r.question}  ",
                  f"**Answerable in the documents:** {'yes, gold answer: ' + gold[0] if r.answerable else 'no'}  ",
                  f"**Assistant:** {res['answer']}  ",
                  f"**Confidence:** {res['confidence']}\n"]
    open("reports/examples.md", "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
