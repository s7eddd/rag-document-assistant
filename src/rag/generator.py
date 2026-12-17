"""Optional LLM answer step. The default 'extractive' mode needs no model.

'ollama' calls a local Ollama server; 'transformers' runs a small open
model from Hugging Face. Both receive the same retrieved passages and are
told to cite them and to say when the answer is not in the context.
"""
import json
import urllib.request

PROMPT = """Answer the question using only the numbered context passages.
Cite the passage numbers you used like [1]. If the answer is not in the
context, reply exactly: I couldn't find a reliable answer to that in the documents.

{context}

Question: {question}
Answer:"""


def build_prompt(question, passages):
    context = "\n\n".join(
        f"[{i}] ({title}) {text}" for i, (_, title, text) in enumerate(passages, start=1)
    )
    return PROMPT.format(context=context, question=question)


def generate_ollama(prompt, model, max_new_tokens=120, host="http://localhost:11434"):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"num_predict": max_new_tokens, "temperature": 0}}).encode()
    req = urllib.request.Request(f"{host}/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["response"].strip()


_PIPE = {}


def generate_transformers(prompt, model, max_new_tokens=120):
    from transformers import pipeline  # optional dependency

    if model not in _PIPE:
        _PIPE[model] = pipeline("text-generation", model=model)
    messages = [{"role": "user", "content": prompt}]
    out = _PIPE[model](messages, max_new_tokens=max_new_tokens, do_sample=False)
    return out[0]["generated_text"][-1]["content"].strip()


def generate(question, passages, cfg):
    mode = cfg.get("generator", "extractive")
    prompt = build_prompt(question, passages)
    if mode == "ollama":
        return generate_ollama(prompt, cfg["ollama_model"], cfg["max_new_tokens"])
    if mode == "transformers":
        return generate_transformers(prompt, cfg["hf_model"], cfg["max_new_tokens"])
    raise ValueError("extractive mode is handled by the assistant itself")
