# RAG Document Assistant

![tests](https://github.com/s7eddd/rag-document-assistant/actions/workflows/ci.yml/badge.svg)

A question answering assistant over a document collection. It finds the right passages, answers with a citation, and **declines to answer when it isn't confident**. I tested it on 11,873 real questions, and half of them have no answer in the documents.

I built this because most RAG demos only show the happy path. In a company setting (HR policies, contracts, internal reports), a wrong answer that sounds confident does more damage than "I don't know". So I measured both parts: how well it finds the right evidence, and how well it knows when to stay quiet.

## What it does

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve top 3 passages<br/>BM25 / dense / hybrid]
    R --> A[Pick the best supported sentence<br/>or pass passages to an LLM]
    A --> G{Guardrail:<br/>confident enough?}
    G -- yes --> Ans[Answer + source citation]
    G -- no --> No[I couldn't find a reliable answer]
```

```
$ python ask.py "What is the chemical symbol for oxygen?"
Oxygen is a chemical element with symbol O and atomic number 8. [source: Oxygen, Oxygen#0]

$ python ask.py "What is the capital of Qatar?"
I couldn't find a reliable answer to that in the documents.
```

There is also a small web app: `streamlit run app.py`.

## Data

[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) dev set: **1,204 Wikipedia passages** from 35 articles and **11,873 questions**, **50% of them unanswerable**. The unanswerable ones were written to look like they should have an answer, which makes them a hard test for a guardrail. The file downloads automatically on first run.

To keep the evaluation honest, I split by **article**, not by question. 10 articles are used to choose settings and train the guardrail, and the other 25 articles (8,626 questions) are only used for the results below. The search always runs over all 1,204 passages.

## Results (test articles)

### 1. Retrieval: is the right passage found?

| Method | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---|---|---|
| **BM25** (used) | **0.800** | **0.915** | **0.940** | **0.860** |
| TF-IDF | 0.758 | 0.897 | 0.927 | 0.832 |
| Dense (LSA vectors) | 0.715 | 0.866 | 0.908 | 0.798 |
| Hybrid RRF (BM25 + dense) | 0.755 | 0.899 | 0.928 | 0.832 |
| Hybrid weighted (BM25 + 0.1 dense) | 0.799 | 0.915 | 0.940 | 0.860 |

```mermaid
xychart-beta
    title "MRR@10 by retriever (test articles)"
    x-axis ["BM25", "TF-IDF", "Dense LSA", "Hybrid RRF", "Hybrid weighted"]
    y-axis "MRR@10" 0.7 --> 0.9
    bar [0.860, 0.832, 0.798, 0.832, 0.860]
```

**Honest finding:** hybrid search did not beat plain BM25 here. My dense vectors are LSA (TF-IDF + SVD), so they carry the same keyword information BM25 already has, and SQuAD questions share many words with their passages. BM25 was chosen on the tune articles and the test results agree. The hybrid code is already in place for real neural embeddings (see *Plugging in an LLM*), and that's where it would be expected to help.

The correct answer is somewhere in the top 3 passages for **92.8%** of answerable questions.

### 2. Answers and the guardrail

The answer step picks the sentence that covers the most important question words. On answerable questions, that sentence contains the correct answer **71.5%** of the time.

The guardrail is a logistic regression trained on 10 signals: how well the best sentence covers the question, the gap to the next best sentence, retrieval scores, whether the question's names and numbers appear in the passage, negation words, and a few others. It predicts "is this answer right?", and the threshold was chosen on the tune articles.

| Strategy | Overall accuracy* | Answers given | Accuracy when it answers | Unanswerable questions declined |
|---|---|---|---|---|
| Always answer | 35.4% | 100% | 35.4% | 0% |
| Guard on BM25 score only | 52.3% | 12.5% | 52.7% | 90.5% |
| **Learned guardrail** | **57.3%** | 37.8% | 56.5% | 71.2% |

\*Correct means a right answer on an answerable question, or a refusal on an unanswerable one.

```mermaid
xychart-beta
    title "Raising the threshold: fewer answers, more of them right"
    x-axis "Confidence threshold" [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    y-axis "Percent" 0 --> 100
    line [37.4, 42.8, 50.1, 56.0, 61.0, 65.9, 71.2]
    line [93.7, 75.7, 55.8, 39.1, 25.1, 12.7, 3.9]
```
*Top line: accuracy when it answers. Bottom line: share of questions answered.*

The threshold is a business decision. A customer facing bot might use 0.6 (answers rarely, but is right two thirds of the time). An internal search tool might use 0.3. The full curve is in `reports/coverage_accuracy_curve.csv`.

**Limits, stated plainly:** the guardrail separates answerable from unanswerable questions with an AUC of only 0.64, because SQuAD 2.0's unanswerable questions are adversarial and a keyword based system can't fully read meaning. An LLM or cross encoder reader is the natural next step. `reports/examples.md` shows wins and failures, including one unanswerable question it answered anyway.

## Plugging in an LLM

The answer step can be switched in `config.yaml`:

```yaml
answer:
  generator: ollama        # or transformers
```

* `ollama` calls a local [Ollama](https://ollama.com) server (default model `qwen2.5:1.5b-instruct`).
* `transformers` runs `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face on CPU.

Both get the same top 3 passages, numbered, and are told to cite them and to say when the answer isn't there. The guardrail still runs first. The results above use the default `extractive` mode, because my build environment couldn't download models. I haven't reported LLM numbers I didn't measure.

## Project structure

```
src/rag/
  data.py        load SQuAD 2.0, build corpus and questions, split by article
  retrieval.py   BM25 (vectorised), TF-IDF, LSA dense, hybrid RRF / weighted fusion
  answer.py      sentence selection, guardrail features, answer matching
  generator.py   optional LLM step (Ollama / transformers) with a citation prompt
  assistant.py   RAGAssistant: retrieve, answer, guard
pipeline.py      full evaluation, writes everything in reports/
ask.py           command line assistant
app.py           Streamlit web app
tests/           9 unit tests, run on every push by GitHub Actions
```

## Run it

```bash
pip install -r requirements.txt
python pipeline.py      # about 15 seconds on a laptop CPU
python ask.py "Who issued the Royal Proclamation of 1763?"
streamlit run app.py
pytest -q
```

## What I'd do next

* Swap LSA for neural embeddings (e.g. `bge-small`) and re-test hybrid search
* Add a cross encoder reranker on the top 20 passages
* Use an LLM reader and measure faithfulness: does every claim match the cited passage?
* Point it at a real document set, such as company policies split into chunks
