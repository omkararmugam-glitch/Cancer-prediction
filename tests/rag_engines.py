"""Do the Gemini and Groq connections survive what really happens: a wrong key, a model that was switched off, a busy service, a used-up
free quota, an empty or cut-off answer? Replays such replies through a stand-in for `requests`; needs no key and no internet.

usage: python tests/rag_engines.py"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag  # noqa: E402

GEMINI = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.8-flash-tts", "gemini-4-argon",
          "gemini-3-flash-preview", "gemini-omni-1.1-flash", "gemini-flash-latest", "gemini-embedding-2"]
GROQ = ["whisper-large-v3", "llama-3.1-8b-instant", "openai/gpt-oss-20b", "openai/gpt-oss-120b", "openai/gpt-oss-safeguard-20b", "qwen/qwen3.8-27b", "meta-llama/llama-prompt-guard-2-22m"]


class Reply:
    def __init__(self, status, body):
        self.status_code, self.body, self.ok, self.text = status, body, status < 400, str(body)

    def json(self):
        return self.body


def fake(script, log):
    """script: {model: [reply, ...]}; replies are used in order and the last one repeats."""
    def get(url, headers=None, **k):
        if "generativelanguage" in url:
            return script.get("list") or Reply(200, {"models": [{"name": "models/" + n, "supportedGenerationMethods": ["generateContent"]} for n in GEMINI]})
        return script.get("list") or Reply(200, {"data": [{"id": n, "active": True} for n in GROQ]})

    def post(url, json=None, **k):
        model = json.get("model") or url.split("/models/")[1].split(":")[0]; log.append((model, json)); q = script.get(model) or script["*"]
        return q.pop(0) if len(q) > 1 else q[0]
    return types.SimpleNamespace(get=get, post=post)


gem = lambda t, why="STOP": Reply(200, {"candidates": [{"content": {"parts": [{"text": "secret plan", "thought": True}, {"text": t}]}, "finishReason": why}]})  # noqa: E731
grq = lambda t, why="stop": Reply(200, {"choices": [{"message": {"content": t}, "finish_reason": why}]})  # noqa: E731
err = lambda s, m: Reply(s, {"error": {"message": m}})  # noqa: E731


def main():
    kb = rag.KnowledgeBase(); hits = kb.context("is it hereditary", "brain", "Glioma"); bad = 0; rag.time = types.SimpleNamespace(sleep=lambda s: None, time=lambda: 1.0)
    names = {v[0]: k for k, v in rag.ENGINES.items()}
    cases = [  # (name, engine, script, expected text in the answer or the error, models that must have been tried)
        ("normal answer", "gemini", {"*": [gem("Mostly not [1].")]}, "Mostly not [1].", ["gemini-3.8-flash"]),
        ("model switched off, next one answers", "gemini", {"gemini-3.8-flash": [err(404, "model not found")], "*": [gem("ok [1]")]}, "ok [1]", ["gemini-3.8-flash", "gemini-3.6-flash"]),
        ("overloaded once, then fine", "gemini", {"*": [err(503, "overloaded"), gem("ok [1]")]}, "ok [1]", ["gemini-3.8-flash"] * 2),
        ("free quota used up, backups answer", "gemini", {"gemini-3.8-flash": [err(429, "quota")], "gemini-3.6-flash": [err(429, "quota")], "gemini-3.5-flash-lite": [err(429, "quota, requests per day")], "*": [gem("ok [1]")]}, "ok [1]",
         ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]),
        ("wrong key stops at once", "gemini", {"list": err(400, "API key not valid")}, "API key not valid", []),
        ("empty answers everywhere", "gemini", {"*": [gem("")]}, "returned no text", ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]),
        ("cut-off answer is marked", "gemini", {"*": [gem("Half an", "MAX_TOKENS")]}, "cut off", ["gemini-3.8-flash"]),
        ("normal answer", "groq", {"*": [grq("Mostly not 【1†L3】 and [2, 3].")]}, "Mostly not [1] and [2][3].", ["openai/gpt-oss-120b"]),
        ("model switched off, next one answers", "groq", {"openai/gpt-oss-120b": [err(400, "The model has been decommissioned")], "*": [grq("ok [1]")]}, "ok [1]", ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]),
        ("free quota used up, backup answers", "groq", {"openai/gpt-oss-120b": [err(429, "rate limit")], "*": [grq("<think>hm</think>ok [1]")]}, "ok [1]", ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]),
        ("wrong key stops at once", "groq", {"list": err(401, "Invalid API Key")}, "Invalid API Key", []),
    ]
    real = sys.modules.get("requests")
    for name, engine, script, want, tried in cases:
        log = []; rag._models_cache.clear(); rag._rest.clear(); sys.modules["requests"] = fake(script, log)
        try:
            got = rag.generate(names[engine], "is it hereditary", hits, "brain: Glioma", key="k" + name)
        except Exception as e:
            got = str(e)
        ok = want in got and [m for m, _ in log] == tried and "secret plan" not in got and "hm" not in got
        bad += not ok; print("OK  " if ok else "FAIL", f"{engine}: {name}", "" if ok else f"-> {got[:120]!r} tried {[m for m, _ in log]}")
    sys.modules["requests"] = real
    for q in ("I want to die", "I am thinking of suicide since the result"):
        ok = "14416" in rag.generate(names["gemini"], q, hits, key="x"); bad += not ok; print("OK  " if ok else "FAIL", "crisis message:", q)
    a = "Most gliomas (about 50%) run in families [1]. They are usually unknown in cause and arise from DNA changes in glial cells [1]. Not medical advice. Please consult a qualified clinician."
    flagged = [x for x, good in rag.check_answer(a, hits, kb.emb)["sentences"] if not good]; ok = len(flagged) == 1 and "50%" in flagged[0]
    bad += not ok; print("OK  " if ok else "FAIL", "a wrong number is flagged, a right sentence and the closing line are not", "" if ok else flagged)
    print("problems:", bad); sys.exit(bool(bad))


if __name__ == "__main__":
    main()
