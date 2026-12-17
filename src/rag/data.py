"""Load SQuAD v2 and turn it into a document corpus plus a question set."""
import json
import os
import urllib.request

import numpy as np
import pandas as pd


def load_squad(path, url=None):
    if not os.path.exists(path):
        if url is None:
            raise FileNotFoundError(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(url, path)
    with open(path, encoding="utf-8") as f:
        articles = json.load(f)["data"]

    passages, questions = [], []
    for article in articles:
        title = article["title"].replace("_", " ")
        for i, para in enumerate(article["paragraphs"]):
            pid = f"{article['title']}#{i}"
            passages.append({"pid": pid, "title": title, "text": para["context"]})
            for qa in para["qas"]:
                answers = sorted({a["text"] for a in qa["answers"]})
                questions.append({
                    "qid": qa["id"],
                    "question": qa["question"].strip(),
                    "pid": pid,
                    "title": title,
                    "answers": answers,
                    "answerable": not qa["is_impossible"],
                })
    return pd.DataFrame(passages), pd.DataFrame(questions)


def split_by_article(questions, n_tune, random_state=42):
    """Hold out whole articles so tuning never sees test topics."""
    titles = np.array(sorted(questions["title"].unique()))
    rng = np.random.default_rng(random_state)
    tune_titles = set(rng.choice(titles, size=n_tune, replace=False))
    is_tune = questions["title"].isin(tune_titles)
    return questions[is_tune].reset_index(drop=True), questions[~is_tune].reset_index(drop=True)
