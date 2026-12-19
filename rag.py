"""Retrieval-augmented explanations for OncoVision predictions.

Knowledge base: curated Markdown files in knowledge/ (one per cancer type), written from
NCI, American Cancer Society, Mayo Clinic, NIDDK, AAD and NHS pages listed in each file.
Each "## " section becomes one retrievable chunk carrying the file's sources.

Retrieval: TF-IDF (word 1-2 grams) restricted to the active module plus general advice,
boosted for chunks tagged with the predicted class. Works fully offline.

Generation (optional): a free Google Gemini or Groq key, a local Ollama model, or a paid
Claude key lets an LLM write a grounded answer from the retrieved chunks with [n] citations.
Without any of these the app shows the single best passage (free extractive answer).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

KB_DIR = Path(__file__).resolve().parent / "knowledge"
MODEL = "claude-opus-5-5"

# Which knowledge-base tags describe each predicted class.
CLASS_TAGS = {
    ("brain", "Glioma"): ["glioma"],
    ("brain", "Meningioma"): ["meningioma"],
    ("brain", "Pituitary"): ["pituitary"],
    ("brain", "No tumor"): ["normal"],
    ("skin", "Benign"): ["benign"],
    ("skin", "Malignant"): ["malignant", "melanoma"],
    ("breast", "Benign"): ["benign"],
    ("breast", "Malignant"): ["malignant"],
    ("breast", "Normal"): ["normal"],
    ("lung", "Benign"): ["benign"],
    ("lung", "Malignant"): ["malignant"],
    ("lung", "Normal"): ["normal", "benign"],
    ("kidney", "Tumor"): ["tumor"],
    ("kidney", "Cyst"): ["cyst"],
    ("kidney", "Stone"): ["stone"],
    ("kidney", "Normal"): ["normal"],
    ("lung_histo", "Adenocarcinoma"): ["adenocarcinoma"],
    ("lung_histo", "Squamous cell carcinoma"): ["squamous"],
    ("lung_histo", "Benign tissue"): ["benign"],
    ("colon_histo", "Adenocarcinoma"): ["adenocarcinoma"],
    ("colon_histo", "Benign tissue"): ["benign"],
    ("oral", "Oral cancer"): ["oral cancer", "malignant"],
    ("oral", "Pre-cancer"): ["pre-cancer"],
    ("oral", "Normal"): ["normal"],
}

# The explanation panel answers these questions for every prediction.
# (label, regex on a section heading, regex on a user question)
ASPECTS = [
    ("What this result means", r"what it|what they are|what it means|of the lung|tissue$|ultrasound$|^normal|^no tumor|nodules", r"\bwhat (is|does|are)|mean|dangerous|serious"),
    ("Why it happens: causes and risk factors", r"cause|why|risk", r"\bwhy\b|cause|risk|happen|reason|heredit|inherit|genetic|gene\b|family|gutka|tobacco|smok|betel|sun"),
    ("Symptoms to watch for", r"symptom|warning", r"symptom|sign|feel|pain|notice"),
    ("Recommended next steps", r"next steps|recommended", r"next|recommend|test|treat|biopsy|surgery|what should"),
    ("How to take care", r"care|prevention|protection|lifestyle|living", r"care|prevent|diet|food|eat|exercise|lifestyle|quit|protect|drive|avoid"),
    ("Who to consult", r"specialist|consult", r"doctor|specialist|consult|who (should|to)|see a|hospital"),
]

DISCLAIMER = ("This is general health information from public medical sources, not medical advice. "
              "Only a doctor can diagnose cancer. Please consult a qualified clinician.")


@dataclass
class Chunk:
    modules: list[str]
    doc_title: str
    heading: str
    tags: list[str]
    text: str
    sources: list[tuple[str, str]] = field(default_factory=list)  # (name, url)

    @property
    def search_text(self) -> str:
        return f"{self.heading} {' '.join(self.tags)} {self.text}"


def _parse(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    meta, body = (m.group(1), m.group(2)) if m else ("", raw)
    modules = re.search(r"^module:\s*(.+)$", meta, re.M)
    modules = [s.strip() for s in modules.group(1).split(",")] if modules else ["all"]
    title = re.search(r"^title:\s*(.+)$", meta, re.M)
    title = title.group(1).strip() if title else path.stem
    sources = [(n.strip(), u.strip()) for n, u in re.findall(r"^\s*-\s*(.+?):\s*(https?://\S+)\s*$", meta, re.M)]
    chunks = []
    for sec in re.split(r"^## ", body, flags=re.M)[1:]:
        heading, _, rest = sec.partition("\n")
        tags_m = re.match(r"\s*Tags:\s*(.+)\n", rest)
        tags = tags_m.group(1).lower().split() if tags_m else []
        text = rest[tags_m.end():].strip() if tags_m else rest.strip()
        chunks.append(Chunk(modules, title, heading.strip(), tags, text, sources))
    return chunks


class KnowledgeBase:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.chunks = [c for p in sorted(kb_dir.glob("*.md")) for c in _parse(p)]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.mat = self.vec.fit_transform([c.search_text for c in self.chunks])

    def _allowed(self, c: Chunk, module: str | None) -> bool:
        return module is None or module in c.modules or "all" in c.modules

    SYNONYMS = {
        "hereditary": "inherited family genetic syndrome", "genetic": "inherited family syndrome",
        "doctor": "specialist consult", "treatment": "treat surgery therapy", "treated": "treatment surgery therapy",
        "cure": "treat surgery", "food": "diet eat", "diet": "food eat", "prevent": "prevention protect",
        "cause": "causes risk factors", "causes": "risk factors", "spread": "stage advanced",
        "dangerous": "spread grade", "gutka": "smokeless tobacco", "smoking": "smoke tobacco",
    }

    def class_in_query(self, module, query):
        """Return the class a question names explicitly (e.g. 'glioma'), if any."""
        q = query.lower()
        for (m, cls), tags in CLASS_TAGS.items():
            if m != module or cls.lower() in ("normal", "no tumor", "benign", "benign tissue"):
                continue
            if cls.lower() in q or any(t in q for t in tags if t not in ("malignant", "normal", "benign")):
                return cls
        return None

    def search(self, query, module=None, cls=None, k=4, include_general=True, min_rel=0.6):
        """Top passages for a question. Weak matches (below min_rel x best score) are dropped."""
        cls = (self.class_in_query(module, query) if module else None) or cls
        expanded = query + " " + " ".join(self.SYNONYMS.get(w.strip("?,.!").lower(), "") for w in query.split())
        qv = self.vec.transform([expanded])
        if qv.nnz == 0 and not any(re.search(q_re, query, re.I) for _, _, q_re in ASPECTS[1:]):
            return []  # nothing in the question overlaps the knowledge base (off-topic)
        sims = (self.mat @ qv.T).toarray().ravel()
        tags = CLASS_TAGS.get((module, cls), [])
        others = [ts for (m, kk), ts in CLASS_TAGS.items() if m == module and kk != cls]
        out = []
        for i, c in enumerate(self.chunks):
            if not self._allowed(c, module) or (not include_general and "all" in c.modules):
                continue
            own = bool(tags) and self._tagged(c, tags)
            if tags and not own and sum(self._tagged(c, ts) for ts in others) == 1:
                continue  # written for a different class (e.g. 'No tumor' when asking about glioma)
            s = sims[i]
            aspect_hit = any(re.search(q_re, query, re.I) and re.search(head_re, c.heading, re.I)
                             for _, head_re, q_re in ASPECTS)
            if s < 0.02 and not aspect_hit:
                continue  # shares no meaningful words with the question
            s += 0.05 if module in c.modules else 0
            s += 0.1 if own else 0
            s += 0.15 if aspect_hit else 0  # the section answers the kind of question asked
            out.append((c, float(s)))
        out.sort(key=lambda x: -x[1])
        if not out or out[0][1] < 0.12:
            return []
        best = out[0][1]
        return [h for h in out[:k] if h[1] >= min_rel * best]

    @staticmethod
    def _tagged(c: Chunk, tags: list[str]) -> bool:
        hay = " ".join(c.tags) + " " + c.heading.lower()
        return any(t in hay for t in tags)

    def explain(self, module: str, cls: str) -> list[tuple[str, Chunk]]:
        """Pick the best passage for each aspect of a prediction (extractive, offline)."""
        tags = CLASS_TAGS.get((module, cls), [])
        sims = (self.mat @ self.vec.transform([cls]).T).toarray().ravel()
        used, result = set(), []
        for label, head_re, _ in ASPECTS:
            others = [ts for (m, k), ts in CLASS_TAGS.items() if m == module and k != cls]
            cands = [(self._tagged(c, tags), sims[i], i) for i, c in enumerate(self.chunks)
                     if module in c.modules and re.search(head_re, c.heading, re.I)
                     # skip sections written for exactly one other class (e.g. tumor causes for a cyst)
                     and (self._tagged(c, tags) or sum(self._tagged(c, ts) for ts in others) != 1)]
            # sections tagged with the predicted class win; similarity breaks ties
            cands = [x for x in cands if x[0]] or cands
            if not cands:
                continue
            i = max(cands, key=lambda x: (x[0], x[1]))[2]
            if i not in used:
                used.add(i)
                result.append((label, self.chunks[i]))
        return result


# ---------------------------------------------------------------- generation with Claude
SYSTEM = """You are a careful medical-information assistant inside OncoVision, a research demo that \
screens medical images with AI. You explain results to patients and students in plain, kind language.

Rules:
- Use ONLY the numbered context passages provided. Cite them inline like [1] or [2][3].
- If the context does not cover the question, say so briefly and suggest asking a doctor. Never invent facts.
- The AI prediction is a screening hint, not a diagnosis. Never say the user has cancer; say the image \
"looks like" or "was classified as". Encourage confirmation by a specialist.
- When relevant, structure the answer with short headings: Why this happens, Recommendations, How to take care, \
Who to consult. Keep it under about 300 words unless asked for more.
- Do not give medicine doses or tell anyone to start or stop a treatment.
- If the user describes emergency symptoms (seizure, severe bleeding, trouble breathing, sudden weakness), \
tell them to seek emergency care now.
- End with one line: "Not medical advice. Please consult a qualified clinician."
"""


ENGINES = {
    # name shown in the app: (provider id, secret / env var holding the key, needs key)
    "Free: knowledge base only (no key)": ("kb", None, False),
    "Google Gemini (free API key)": ("gemini", "GEMINI_API_KEY", True),
    "Groq (free API key)": ("groq", "GROQ_API_KEY", True),
    "Ollama (free, runs on your computer)": ("ollama", None, False),
    "Claude by Anthropic (paid API key)": ("claude", "ANTHROPIC_API_KEY", True),
}


def secret(name: str | None, default: str | None = None) -> str | None:
    """Read a setting from the environment or Streamlit secrets."""
    if not name:
        return default
    if os.environ.get(name):
        return os.environ[name]
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


def api_key() -> str | None:  # kept for backwards compatibility
    return secret("ANTHROPIC_API_KEY")


def default_engine() -> str:
    """First engine whose key is configured; otherwise the free knowledge-base mode."""
    for label, (_, env, _) in ENGINES.items():
        if env and secret(env):
            return label
    return next(iter(ENGINES))


def format_context(hits: list[tuple[Chunk, float]]) -> str:
    parts = []
    for i, (c, _) in enumerate(hits, 1):
        src = "; ".join(n for n, _ in c.sources[:3])
        parts.append(f"[{i}] {c.doc_title} — {c.heading}\n{c.text}\n(Sources: {src})")
    return "\n\n".join(parts)


def _prompt(question, hits, prediction):
    return (f"Current AI prediction: {prediction or 'none'}\n\n"
            f"Context passages:\n{format_context(hits)}\n\nQuestion: {question}")


def _history(history):
    return [{"role": m["role"], "content": m["content"]} for m in (history or [])[-6:]
            if m["role"] in ("user", "assistant")]


def ask_claude(question, hits, prediction, history=None, key=None) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=key or secret("ANTHROPIC_API_KEY"))
    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM,
        messages=_history(history) + [{"role": "user", "content": _prompt(question, hits, prediction)}],
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # retry on a fallback model if a safety classifier declines
    )
    if resp.stop_reason == "refusal":
        return "The assistant could not answer this question. " + DISCLAIMER
    return "".join(b.text for b in resp.content if b.type == "text").strip()


_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
_gemini_model_cache: dict[str, str] = {}


def gemini_model(key: str) -> str:
    """GEMINI_MODEL if set; otherwise the newest stable 'flash' model this key can use."""
    if secret("GEMINI_MODEL"):
        return secret("GEMINI_MODEL")
    if key in _gemini_model_cache:
        return _gemini_model_cache[key]
    import requests

    chosen = "gemini-flash-latest"
    try:
        r = requests.get(f"{_GEMINI_URL}/models", params={"pageSize": 200}, headers={"x-goog-api-key": key}, timeout=20)
        r.raise_for_status()
        names = [m["name"].split("/", 1)[1] for m in r.json().get("models", [])
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
        bad = ("preview", "exp", "tts", "image", "live", "audio", "lite", "embedding", "thinking", "native")
        flash = [n for n in names if "flash" in n and not any(t in n for t in bad)]
        version = lambda n: [int(x) for x in re.findall(r"\d+", n)]
        if flash:
            chosen = max(flash, key=version)
    except Exception:
        pass
    _gemini_model_cache[key] = chosen
    return chosen


def ask_gemini(question, hits, prediction, history=None, key=None) -> str:
    import requests

    key = key or secret("GEMINI_API_KEY")
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in _history(history)]
    contents.append({"role": "user", "parts": [{"text": _prompt(question, hits, prediction)}]})
    model = gemini_model(key)
    config = {"temperature": 0.2, "maxOutputTokens": 2048}
    if re.match(r"gemini-([3-9]|flash-latest)", model):
        config["thinkingConfig"] = {"thinkingLevel": "low"}  # much faster; the answer is grounded in passages
    r = requests.post(f"{_GEMINI_URL}/models/{model}:generateContent", headers={"x-goog-api-key": key},
                      json={"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": contents,
                            "generationConfig": config}, timeout=120)
    _check(r)
    cands = r.json().get("candidates", [])
    text = "".join(p.get("text", "") for c in cands[:1] for p in c.get("content", {}).get("parts", []))
    if not text:
        raise RuntimeError("Gemini returned no text")
    return text.strip()


def ask_groq(question, hits, prediction, history=None, key=None) -> str:
    import requests

    key = key or secret("GROQ_API_KEY")
    msgs = [{"role": "system", "content": SYSTEM}] + _history(history) + \
        [{"role": "user", "content": _prompt(question, hits, prediction)}]
    r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                      headers={"Authorization": f"Bearer {key}"},
                      json={"model": secret("GROQ_MODEL", "llama-3.3-70b-versatile"), "messages": msgs,
                            "temperature": 0.2, "max_tokens": 2048}, timeout=90)
    _check(r)
    return r.json()["choices"][0]["message"]["content"].strip()


def ask_ollama(question, hits, prediction, history=None, key=None) -> str:
    import requests

    host = secret("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    msgs = [{"role": "system", "content": SYSTEM}] + _history(history) + \
        [{"role": "user", "content": _prompt(question, hits, prediction)}]
    r = requests.post(f"{host}/api/chat", json={"model": secret("OLLAMA_MODEL", "llama3.2"), "messages": msgs,
                                                "stream": False, "options": {"temperature": 0.2}}, timeout=300)
    _check(r)
    return r.json()["message"]["content"].strip()


def _check(r):
    """Raise with the provider's own error message (e.g. 'API key not valid')."""
    if not r.ok:
        try:
            err = r.json().get("error", r.text)
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        except Exception:
            msg = r.text[:200]
        raise RuntimeError(f"HTTP {r.status_code}: {msg}")


PROVIDERS = {"claude": ask_claude, "gemini": ask_gemini, "groq": ask_groq, "ollama": ask_ollama}


def generate(engine: str, question, hits, prediction=None, history=None, key=None) -> str:
    """Answer with the chosen engine. The free 'kb' engine (or no passages) answers extractively."""
    provider = ENGINES.get(engine, ("kb",))[0]
    if provider == "kb" or not hits:
        return extractive_answer(hits)
    return PROVIDERS[provider](question, hits, prediction, history, key)


def extractive_answer(hits):
    """Free, offline answer: the best passage in full, plus a second one only if it is nearly as relevant."""
    if not hits:
        return ("I couldn't find that in the knowledge base. Try asking about causes, symptoms, next steps, "
                "care or which doctor to see, or ask a doctor directly.\n\n_" + DISCLAIMER + "_")
    (top, s0), rest = hits[0], hits[1:]
    parts = [f"**{top.heading}** [1]\n\n{top.text}"]
    for j, (c, s) in enumerate(rest, 2):
        if s >= 0.85 * s0:
            parts.append(f"**{c.heading}** [{j}]\n\n{c.text}")
            break
    return "\n\n".join(parts) + f"\n\n_{DISCLAIMER}_"


def sources_md(hits: list[tuple[Chunk, float]]) -> str:
    lines, seen = [], set()
    for i, (c, _) in enumerate(hits, 1):
        links = ", ".join(f"[{n}]({u})" for n, u in c.sources if u not in seen)
        seen.update(u for _, u in c.sources)
        lines.append(f"{i}. *{c.doc_title} — {c.heading}*" + (f": {links}" if links else ""))
    return "\n".join(lines)
