"""Retrieval-augmented explanations for OncoVision predictions.

Knowledge base: curated Markdown files in knowledge/ (one per cancer type), written from
NCI, American Cancer Society, Mayo Clinic, NIDDK, AAD and NHS pages listed in each file.
Each "## " section becomes one retrievable chunk carrying the file's sources.

Retrieval: TF-IDF (word 1-2 grams) restricted to the active module plus general advice,
boosted for chunks tagged with the predicted class. Works fully offline.

Generation (optional): when an Anthropic API key is available, Claude writes a grounded
answer from the retrieved chunks with [n] citations. Without a key the app shows the
retrieved passages themselves (extractive answer).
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
    ("skin", "Malignant"): ["malignant"],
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
    ("What this result means", r"what it|what they are|what it means|of the lung|tissue$|ultrasound$|^normal|^no tumor|nodules", r"\bwhat (is|does)|mean"),
    ("Why it happens: causes and risk factors", r"cause|why|risk", r"\bwhy\b|cause|risk|happen|reason|gutka|tobacco|smok|betel|sun"),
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

    def search(self, query: str, module: str | None = None, cls: str | None = None, k: int = 5,
               include_general: bool = True) -> list[tuple[Chunk, float]]:
        sims = (self.mat @ self.vec.transform([query]).T).toarray().ravel()
        tags = CLASS_TAGS.get((module, cls), [])
        out = []
        for i, c in enumerate(self.chunks):
            if not self._allowed(c, module) or (not include_general and "all" in c.modules):
                continue
            s = sims[i]
            if module in c.modules:
                s += 0.05
            if tags and self._tagged(c, tags):
                s += 0.15
            for _, head_re, q_re in ASPECTS:  # boost sections answering the kind of question asked
                if re.search(q_re, query, re.I) and re.search(head_re, c.heading, re.I):
                    s += 0.1
            out.append((c, float(s)))
        out.sort(key=lambda x: -x[1])
        return out[:k]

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


def api_key() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None


def format_context(hits: list[tuple[Chunk, float]]) -> str:
    parts = []
    for i, (c, _) in enumerate(hits, 1):
        src = "; ".join(n for n, _ in c.sources[:3])
        parts.append(f"[{i}] {c.doc_title} — {c.heading}\n{c.text}\n(Sources: {src})")
    return "\n\n".join(parts)


def ask_claude(question: str, hits: list[tuple[Chunk, float]], prediction: str | None,
               history: list[dict] | None = None, key: str | None = None) -> str:
    """Grounded answer from Claude. Raises on API errors so the caller can fall back."""
    import anthropic

    client = anthropic.Anthropic(api_key=key or api_key())
    context = format_context(hits)
    user = (f"Current AI prediction: {prediction or 'none'}\n\n"
            f"Context passages:\n{context}\n\nQuestion: {question}")
    messages = [m for m in (history or [])[-6:] if m["role"] in ("user", "assistant")]
    messages.append({"role": "user", "content": user})
    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM,
        messages=messages,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # retry on a fallback model if a safety classifier declines
    )
    if resp.stop_reason == "refusal":
        return "The assistant could not answer this question. " + DISCLAIMER
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def extractive_answer(hits: list[tuple[Chunk, float]], n: int = 3) -> str:
    """Offline answer: the most relevant passages, quoted with their numbers."""
    if not hits or hits[0][1] < 0.05:
        return "I couldn't find this in the knowledge base. Please ask a doctor. " + DISCLAIMER
    parts = [f"**[{i}] {c.heading}**\n\n{c.text}" for i, (c, _) in enumerate(hits[:n], 1)]
    return "\n\n".join(parts) + f"\n\n_{DISCLAIMER}_"


def sources_md(hits: list[tuple[Chunk, float]]) -> str:
    lines, seen = [], set()
    for i, (c, _) in enumerate(hits, 1):
        links = ", ".join(f"[{n}]({u})" for n, u in c.sources if u not in seen)
        seen.update(u for _, u in c.sources)
        lines.append(f"{i}. *{c.doc_title} — {c.heading}*" + (f": {links}" if links else ""))
    return "\n".join(lines)
