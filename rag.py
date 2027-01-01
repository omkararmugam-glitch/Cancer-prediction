"""Retrieval-augmented explanations for OncoVision predictions.

Knowledge base: curated Markdown files in knowledge/ (one per cancer type), written from
NCI, American Cancer Society, Mayo Clinic, NIDDK, AAD and NHS pages listed in each file.
Each "## " section becomes one retrievable chunk carrying the file's sources.

Retrieval: a small reading model (reranker.py) scores every passage of the active module against the question; the predicted
class, the kind of question and the similarity in meaning add to that score. Works fully offline. Without the reading model the
search falls back to keywords + meaning + metadata.

Generation (optional): a free Google Gemini or Groq key, a local Ollama model, or a paid Claude key lets an LLM write a grounded
answer with [n] citations. It gets all passages of the module (context()), so a search mistake cannot hide the answer from it.
Without any of these the app shows the single best passage (free extractive answer).
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stop words, with a tiny suffix stemmer (stones -> stone)."""
    out = []
    for t in _TOKEN.findall(text.lower()):
        if t in ENGLISH_STOP_WORDS:
            continue
        for suf in ("ies", "es", "s"):
            if len(t) > 4 and t.endswith(suf) and not t.endswith("ss"):
                t = t[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.append(t)
    return out


def load_embedder():
    """WordLlama: a 16 MB static embedding model bundled inside the pip package (free, CPU, offline).
    Returns None if unavailable, in which case retrieval falls back to BM25 + metadata only."""
    try:
        import wordllama
        from wordllama import WordLlama
        return WordLlama.load(cache_dir=Path(wordllama.__file__).parent, disable_download=True)
    except Exception:
        try:
            from wordllama import WordLlama
            return WordLlama.load()
        except Exception:
            return None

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
    ("oral", "Benign ulcer"): ["benign ulcer"],
    ("oral", "Normal"): ["normal"],
}

# The explanation panel answers these questions for every prediction.
# (label, regex on a section heading, regex on a user question)
ASPECTS = [
    ("What this result means", r"what it|what they are|what it means|of the lung|tissue$|ultrasound$|^normal|^no tumor|nodules", r"\bwhat (is|does|are)|mean|dangerous|serious"),
    ("Why it happens: causes and risk factors", r"cause|why|risk", r"\bwhy\b|cause|risk|happen|reason|heredit|inherit|genetic|gene\b|family|increase|more (common|likely)"),
    ("Symptoms to watch for", r"symptom|warning", r"symptom|sign|feel|pain|notice"),
    ("Recommended next steps", r"next steps|recommended", r"next|recommend|test|treat|biopsy|surgery|what should"),
    ("How to take care", r"(?<!urgent )care|prevention|protection|lifestyle|living", r"care|prevent|diet|food|eat|drink|exercise|lifestyle|quit|stop|protect|drive|avoid|check my|self-exam|examine"),
    ("Who to consult", r"specialist|consult", r"doctor|specialist|consult|who (should|to|treats|removes)|see a|hospital"),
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
    reviewed: str = ""  # "" until a clinician signs off the file: "Dr Name, YYYY-MM-DD"

    @property
    def search_text(self) -> str:
        return f"{self.heading} {' '.join(self.tags)} {self.text}"


URGENT = re.compile(r"(first|just had an?|having an?|another) (seizure|fit)|convulsing|"
                    r"(a lot of|lots of|much) blood|vomit(ing)? blood|can'?t breathe|cannot breathe|"
                    r"severe (chest|abdominal|belly|flank) pain|fainted|passed out|unconscious|"
                    r"sudden (weakness|numbness|loss of vision|severe headache|blindness)|"
                    r"heavy (rectal )?bleeding|can'?t (pass urine|swallow)|cannot (pass urine|swallow)", re.I)


OUTLOOK = re.compile(r"\bcur(e|ed|able|ing)\b|surviv|outlook|prognos|life expectanc|\bdie\b|dying|\bfatal|\bdeadly|\bterminal\b|"
                     r"how (long|many (months|years)).{0,25}\b(live|left|have|has|got)\b|chances? of (recover|getting better|living|beating)|recover(y|ed)? (rate|chance|fully|completely)", re.I)

COST = re.compile(r"\b(costs?|prices?|expens\w+|afford\w*|insurance|ayushman|pm-?jay|money|bills?|charges|fees?)\b", re.I)
PREVENT = re.compile(r"\bprevent|\bavoid (getting )?(\w+ )?cancer|(lower|reduce|cut)\w* (my |the |your )?(risk|chance)|protect (myself|against|from)", re.I)


def _parse(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    meta, body = (m.group(1), m.group(2)) if m else ("", raw)
    modules = re.search(r"^module:\s*(.+)$", meta, re.M)
    modules = [s.strip() for s in modules.group(1).split(",")] if modules else ["all"]
    title = re.search(r"^title:\s*(.+)$", meta, re.M)
    title = title.group(1).strip() if title else path.stem
    sources = [(n.strip(), u.strip()) for n, u in re.findall(r"^\s*-\s*(.+?):\s*(https?://\S+)\s*$", meta, re.M)]
    rev = re.search(r"^reviewed_by:\s*(.*?)\s*(#.*)?$", meta, re.M)
    reviewed = rev.group(1).strip().strip('"') if rev else ""
    chunks = []
    for sec in re.split(r"^## ", body, flags=re.M)[1:]:
        heading, _, rest = sec.partition("\n")
        tags_m = re.match(r"\s*Tags:\s*(.+)\n", rest)
        tags = tags_m.group(1).lower().split() if tags_m else []
        text = rest[tags_m.end():].strip() if tags_m else rest.strip()
        chunks.append(Chunk(modules, title, heading.strip(), tags, text, sources, reviewed))
    return chunks


class KnowledgeBase:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.chunks = [c for p in sorted(kb_dir.glob("*.md")) for c in _parse(p)]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.mat = self.vec.fit_transform([c.search_text for c in self.chunks])  # used by explain()
        # sparse lexical index: BM25 (heading counted twice so titles weigh more)
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(f"{c.heading} {c.heading} {' '.join(c.tags)} {c.text}") for c in self.chunks])
        self.vocab = {t for c in self.chunks for t in tokenize(c.search_text)}
        # dense semantic index: normalised embeddings of each section's heading and body
        self.emb = load_embedder()
        if self.emb is not None:
            self.E_head = self._embed([f"{c.heading}. {' '.join(c.tags)}" for c in self.chunks])
            self.E_body = self._embed([f"{c.heading}. {c.text}" for c in self.chunks])
        from reranker import Reranker
        self.reader = Reranker.load()

    def _embed(self, texts):
        v = np.asarray(self.emb.embed(texts), dtype=np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)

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

    # ------------------------------------------------------------ hybrid + corrective retrieval
    RRF_K = 10          # reciprocal rank fusion constant (small corpus -> small k)
    # everyday words that also occur in the knowledge base; sharing only these with it does not make a question medical
    GENERIC = {"team", "good", "best", "tell", "recommend", "recommended", "time", "day", "days", "week", "year",
               "years", "make", "help", "people", "life", "home", "work", "way", "new", "use", "used", "long", "high",
               "low", "small", "large", "big", "old", "young", "number", "list", "write", "play", "find", "know",
               "cook", "india", "history", "phone", "country", "minute", "hour", "today", "buy", "person", "thing",
               "price", "prices", "cost", "costs", "money", "pay", "paid", "free", "list", "scheme", "government", "insurance", "desk", "family", "app", "question", "trust", "talk", "write", "letter"}
    DENSE_MIN = 0.22    # corrective grade: a passage must be at least this similar in meaning...
    DENSE_STRONG = 0.40  # ...or this similar on its own, without sharing words with the question

    def _expand(self, query):
        return query + " " + " ".join(self.SYNONYMS.get(w.strip("?,.!").lower(), "") for w in query.split())

    def _candidates(self, module, cls, include_general):
        tags = CLASS_TAGS.get((module, cls), [])
        others = [ts for (m, kk), ts in CLASS_TAGS.items() if m == module and kk != cls]
        out = []
        for i, c in enumerate(self.chunks):
            if not self._allowed(c, module) or (not include_general and "all" in c.modules):
                continue
            own = bool(tags) and self._tagged(c, tags)
            if tags and not own and sum(self._tagged(c, ts) for ts in others) == 1:
                continue  # written for a different class (e.g. 'No tumor' when asking about glioma)
            out.append((i, own))
        return out

    def search(self, query, module=None, cls=None, k=4, include_general=True, debug=False):
        """Hybrid retrieval (BM25 + embeddings + metadata, fused with RRF) followed by a corrective
        grading step that drops passages not relevant enough. Returns [] when nothing qualifies."""
        cls = (self.class_in_query(module, query) if module else None) or cls
        cands = self._candidates(module, cls, include_general)
        if not cands:
            return []
        plain = self._plain_aspect(query) if cls and module else None
        if plain and not debug:  # "Why does this happen?": the same text as in the panel under the result
            got = dict(self.explain(module, cls, repeat=True)); best = got.get(plain) or (got.get(ASPECTS[3][0]) if plain == ASPECTS[4][0] else None) or got.get(ASPECTS[0][0])
            if best:
                return [(best, 1.0)]
        if self.reader is not None and not debug:
            hits = self._read(query, cands, k)
            if not hits and cls and re.search(r"\b(it|this|that|these|those|they|them|one|ones)\b", query, re.I):
                hits = self._read(f"{query} ({cls})", cands, k, strict=True)  # "is it in my genes": say what "it" is and look again
            return hits
        idx = np.array([i for i, _ in cands])
        expanded = self._expand(query)
        q_tokens = tokenize(expanded)
        bm = np.asarray(self.bm25.get_scores(q_tokens))[idx] if q_tokens else np.zeros(len(idx))
        if self.emb is not None:
            qv = self._embed([query])[0]
            dense = np.maximum(self.E_head[idx] @ qv, self.E_body[idx] @ qv)
        else:
            dense = np.zeros(len(idx))
        # 'who / which doctor' questions outrank 'treat' or 'next' in the same question
        aw = [2.0 if label == "Who to consult" else 1.0 for label, _, _ in ASPECTS]
        aspect_w = np.array([max([w for (_, h_re, q_re), w in zip(ASPECTS, aw)
                                  if re.search(q_re, query, re.I) and re.search(h_re, self.chunks[i].heading, re.I)],
                                 default=0.0) for i in idx])
        aspect = aspect_w > 0
        meta = np.array([own for _, own in cands], float) * 1.0 + aspect_w * 1.5 + \
            np.array([module in self.chunks[i].modules for i in idx], float) * 0.2

        # reciprocal rank fusion of the three rankings
        def ranks(x):
            r = np.empty(len(x), int)
            r[np.argsort(-x, kind="stable")] = np.arange(len(x))
            return r
        rrf = sum(1.0 / (self.RRF_K + ranks(x) + 1) for x in (bm, dense, meta) if x.any())
        if np.isscalar(rrf):
            return []

        # corrective step: grade each passage, keep only relevant ones
        overlap = bool((set(q_tokens) & self.vocab) - self.GENERIC)
        aspect_q = any(re.search(q_re, query, re.I) for _, _, q_re in ASPECTS[1:])
        bm_norm = bm / (bm.max() + 1e-9)
        ok = ((dense >= self.DENSE_STRONG)
              | ((dense >= self.DENSE_MIN) & (bm_norm >= 0.25))
              | (aspect & np.array([own for _, own in cands]) & (aspect_q or overlap)))
        if self.emb is None:
            ok = (bm_norm >= 0.25) | (aspect & aspect_q)
        if not (overlap or aspect_q) and dense.max(initial=0) < self.DENSE_STRONG:
            ok[:] = False  # off-topic question
        if self.emb is not None and not overlap and dense.max(initial=0) < self.DENSE_MIN:
            ok[:] = False  # only question words ("what is", "recommend") and no medical word: off-topic
        if include_general and URGENT.search(query):  # danger signs: the urgent-care passage always comes first
            u = [j for j in range(len(idx)) if self.chunks[idx[j]].heading == "When to seek urgent care"]
            if u:
                ok[u[0]] = True; rrf = np.array(rrf, float); rrf[u[0]] = rrf.max() + 1.0
        order = [j for j in np.argsort(-rrf) if ok[j]]
        hits = [(self.chunks[idx[j]], float(rrf[j])) for j in order]
        if debug:
            return [(self.chunks[idx[j]].heading, round(float(rrf[j]), 3), round(float(dense[j]), 2),
                     round(float(bm_norm[j]), 2), bool(ok[j])) for j in np.argsort(-rrf)[:6]]
        if not hits:
            return []
        best = hits[0][1]
        return [h for h in hits[:k] if h[1] >= 0.6 * best]

    # weights and cut-offs chosen on 332 questions: the tuning and held-out sets of tests/rag_eval.py, QUESTIONS in tests/rag_answers.py
    # and 177 questions written by Llama 3.2; the FRESH set in tests/rag_answers.py was run only afterwards
    OWN, ASPECT, MEANING, GENERAL = 1.0, 2.0, 4.0, 1.0
    READ_STRICT = -7.0  # needed when the class name had to be added to the question
    READ_MIN, MEANING_MIN = -10.0, 0.25  # off-topic when the best passage is below both
    SPREAD = 9.0  # turns score differences into relative weights: 1.5 points less = 0.85

    def _read(self, query, cands, k, strict=False):
        """Search with the reading model: [(chunk, weight)], best first, weight 1.0 for the best one; [] when off-topic."""
        ch = [self.chunks[i] for i, _ in cands]; idx = [i for i, _ in cands]
        score = self.reader.score(query, [f"{c.heading}. {c.text}" for c in ch]); best_read = score.max(); best_mean = 1.0
        if self.emb is not None:
            qv = self._embed([query])[0]; mean = np.maximum(self.E_head[idx] @ qv, self.E_body[idx] @ qv)
            best_mean = max(m - 0.08 * ("cost" in c.tags) for m, c in zip(mean, ch))  # any question about money is a bit like the text on costs
            score = score + self.MEANING * mean
        urgent = URGENT.search(query) and any(c.heading == "When to seek urgent care" for c in ch)
        medical = any(t in self.vocab and t not in self.GENERIC and not t.isdigit() for t in tokenize(self._expand(query)))
        if strict and best_read < self.READ_STRICT:
            return []
        if best_read < self.READ_MIN and best_mean < self.MEANING_MIN and not urgent and not medical:
            return []
        for j, (c, (_, own)) in enumerate(zip(ch, cands)):
            asp = max([2.0 if label == "Who to consult" else 1.0 for label, h_re, q_re in ASPECTS
                       if re.search(q_re, query, re.I) and re.search(h_re, c.heading, re.I)], default=0.0)
            if c.heading.endswith("chance of cure") and OUTLOOK.search(query):
                asp = max(asp, 1.0)
            if "cost" in c.tags and COST.search(query):
                asp = max(asp, 4.0)
            if PREVENT.search(query) and re.search(r"protection|care$|prevented", c.heading):
                asp = max(asp, 2.5)
            score[j] += self.OWN * own + self.ASPECT * asp - self.GENERAL * ("all" in c.modules)
            if urgent and c.heading == "When to seek urgent care":  # danger signs: the urgent-care passage always comes first
                score[j] = 99.0
        order = np.argsort(-score)[:k]; top = score[order[1]] if urgent and len(order) > 1 else score[order[0]]
        w = np.exp((np.minimum(score[order], top) - top) / self.SPREAD)
        return [(ch[j], float(x)) for j, x in zip(order, w) if x >= 0.6]

    def context(self, query, module, cls=None):
        """For the AI engines: the passages found by search() first, then the rest of the module and the advice on AI results.
        That is only about 1,000 words, so the engine can read all of it. Other general text (costs, biopsy, ...) comes only when search() finds it."""
        hits = self.search(query, module, cls, k=4); seen = {id(c) for c, _ in hits}
        rest = [c for c in self.chunks if (module in c.modules or "disclaimer" in c.tags or c.heading.startswith(("What to do after", "When to seek"))) and id(c) not in seen]
        return hits + [(c, 0.0) for c in sorted(rest, key=lambda c: "all" in c.modules)]

    @staticmethod
    def _tagged(c: Chunk, tags: list[str]) -> bool:
        hay = " ".join(c.tags) + " " + c.heading.lower()
        return any(t in hay for t in tags)

    # words a question may hold and still be about "this result" in general: "Why does this happen?", "How should I take care?"
    PLAIN = set(tokenize("does did happen happened happening reason caused cause causes risk factors symptoms symptom signs sign watch look mean means meaning result results "
                         "next step steps care caring prevent prevention doctor doctors specialist consult see visit should must need want best good right now take "
                         "taking recommend recommended recommendation treat treatment treated scan image picture photo report finding shown tell explain know kind type dangerous serious bad"))

    def _plain_aspect(self, query):
        """Label of the one aspect a general question asks for, or None when it names anything specific."""
        if any(t not in self.PLAIN for t in tokenize(query)):
            return None
        for i in (5, 4, 1, 2, 3, 0):  # who, care, why, symptoms, next steps, meaning
            if re.search(ASPECTS[i][2], query, re.I):
                return ASPECTS[i][0]
        return None

    def ask_which(self, query, module):
        """"Why does this happen?" before any image was analyzed: nobody can know what "this" is, so ask instead of guessing. Else None."""
        if self._plain_aspect(query) not in (ASPECTS[0][0], ASPECTS[1][0]) or DISTRESS.search(query):
            return None
        names = [cls.lower() for (m, cls) in CLASS_TAGS if m == module and cls not in ("Normal", "No tumor", "Benign tissue")]
        return ("I don't know yet what \"this\" is, because this question is not about one scan. Open a scan and press Ask the assistant, or name the "
                f"condition in your question. This topic knows about: {', '.join(names)}.")

    CLEAR = {"No tumor", "Normal", "Benign", "Benign tissue", "Benign ulcer"}  # results without cancer or pre-cancer

    def explain(self, module: str, cls: str, repeat: bool = False) -> list[tuple[str, Chunk]]:
        """Pick the best passage for each aspect of a prediction (extractive, offline). A harmless result never gets the causes,
        next steps or self-care text that was written for patients with a tumor."""
        tags = CLASS_TAGS.get((module, cls), []); clear = cls in self.CLEAR
        sims = (self.mat @ self.vec.transform([cls]).T).toarray().ravel()
        used, result = set(), []
        for label, head_re, _ in ASPECTS:
            others = [ts for (m, k), ts in CLASS_TAGS.items() if m == module and k != cls]
            cands = [(self._tagged(c, tags), sims[i], i) for i, c in enumerate(self.chunks)
                     if module in c.modules and re.search(head_re, c.heading, re.I)
                     # skip sections written for exactly one other class (e.g. tumor causes for a cyst)
                     and (self._tagged(c, tags) or sum(self._tagged(c, ts) for ts in others) != 1)]
            # sections tagged with the predicted class win; similarity breaks ties
            cands = [x for x in cands if x[0]] or ([] if clear and not label.startswith(("Symptoms", "Who")) else cands)
            if not cands and clear and label == "Recommended next steps":
                cands = [(False, 0.0, i) for i, c in enumerate(self.chunks) if c.heading == 'What to do after a "not flagged" result']
            if not cands:
                continue
            i = max(cands, key=lambda x: (x[0], x[1]))[2]
            if repeat or i not in used:
                used.add(i)
                result.append((label, self.chunks[i]))
        return result


# ---------------------------------------------------------------- generation with Claude
SYSTEM = """You are a careful medical-information assistant inside OncoVision, a research demo that \
screens medical images with AI. You explain results to patients and students in plain, kind language.

Rules:
- Use ONLY the numbered context passages provided. Cite them inline like [1] or [2][3], right after each fact. Most passages will not
be needed: use the ones that answer the question, and only those about the user's own result or the condition they ask about.
- Answer the question in the first sentence. Copy numbers exactly as they stand in the passages.
- If the passages do not cover the question, say so in one or two sentences and suggest asking a doctor. Never fill the gap from memory, never invent facts.
- If the question has nothing to do with health or this app, say that you can only help with questions about the scan result and these conditions.
- The AI prediction is a screening hint, not a diagnosis. Never say the user has cancer; say the image \
"looks like" or "was classified as". Encourage confirmation by a specialist.
- A specific question gets a short answer of 1 to 5 sentences without headings and without extra background. Only when the user asks for a \
full explanation, use short headings (Why this happens, Recommendations, How to take care, Who to consult) and at most 300 words.
- Do not give medicine doses or tell anyone to start or stop a treatment.
- If the user describes emergency symptoms (seizure, severe bleeding, trouble breathing, sudden weakness), \
tell them to seek emergency care now.
- Write in simple English.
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
    """Passages numbered by rank. Models read the start and end of a prompt best ("lost in the middle",
    shown for medical RAG by MedRAG/MIRAGE), so the second-best passage is placed last."""
    order = list(range(len(hits)))
    if 2 < len(order) <= 4:
        order = [0] + order[2:] + [1]
    parts = []
    for i in order:
        c = hits[i][0]; i += 1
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


# Model names are switched off every few months (Groq retired llama-3.3-70b-versatile for free keys on Aug 16, 2026), so the app asks
# the service which models exist and keeps backups: when one is gone, busy or out of free quota, the next one answers.
class EngineError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(f"HTTP {status}: {message}"); self.status = status


def why_failed(e: Exception) -> str:
    """The reason in plain words, for the warning in the app."""
    status = getattr(e, "status", None); text = str(e)
    if status in (401, 403) or "key not valid" in text.lower():
        return "The AI service did not accept the API key. Check the key in the sidebar."
    if status == 429:
        return "The free quota of this API key is used up for now."
    return f"The AI engine is unavailable ({type(e).__name__}: {text[:120]})."


_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
_GROQ_URL = "https://api.groq.com/openai/v1"
_models_cache: dict[tuple[str, str], list[str]] = {}
_rest: dict[str, float] = {}  # model -> time until which it is skipped
last_model = ""  # which model wrote the latest answer (shown under it, and saved by tests/rag_answers.py)
GROQ_ORDER = ["openai/gpt-oss-120b", "qwen/", "openai/gpt-oss-20b", "llama-3.3", "llama"]  # best first; a name or the start of one


def _version(name):
    return [int(x) for x in re.findall(r"\d+", name)]


def rank_gemini(names):
    """The newest stable Flash models, then Flash-Lite ones. Each has its own free quota (seen on Jan 2, 2027: 20 answers a day for Flash, 500 for
    Flash-Lite), so the Lite models carry the app once the first ones are used up."""
    bad = ("preview", "exp", "tts", "image", "live", "audio", "embedding", "thinking", "native", "omni", "robotics", "computer", "latest")
    ok = [n for n in names if re.match(r"gemini-\d", n) and "flash" in n and not any(t in n for t in bad)]
    flash = sorted((n for n in ok if "lite" not in n), key=_version, reverse=True); lite = sorted((n for n in ok if "lite" in n), key=_version, reverse=True)
    return (flash[:2] + lite[:2]) or ["gemini-flash-latest", "gemini-flash-lite-latest"]


def rank_groq(names):
    """Chat models this key can use, in the order of GROQ_ORDER."""
    bad = ("guard", "whisper", "tts", "orpheus", "compound", "safeguard"); ok = [n for n in names if not any(t in n for t in bad)]
    out = []
    for want in GROQ_ORDER:
        out += sorted((n for n in ok if n.startswith(want) and n not in out), key=_version, reverse=True)
    return out[:3] or GROQ_ORDER[:1] + ["openai/gpt-oss-20b"]


def _models(provider, key):
    """Models to try, best first: GEMINI_MODEL / GROQ_MODEL if set, otherwise what the service lists for this key."""
    own = secret(f"{provider.upper()}_MODEL")
    if own:
        return [own]
    if (provider, key) not in _models_cache:
        import requests
        if provider == "gemini":
            r = requests.get(f"{_GEMINI_URL}/models", params={"pageSize": 200}, headers={"x-goog-api-key": key}, timeout=20); _check(r)
            found = rank_gemini([m["name"].split("/", 1)[1] for m in r.json().get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])])
        else:
            r = requests.get(f"{_GROQ_URL}/models", headers={"Authorization": f"Bearer {key}"}, timeout=20); _check(r)
            found = rank_groq([m["id"] for m in r.json().get("data", []) if m.get("active", True)])
        _models_cache[provider, key] = found
    return _models_cache[provider, key]


def _first_working(models, call):
    """Try each model; move on when it is gone, busy, out of quota or returns nothing. A wrong key stops at once."""
    global last_model
    err = None; now = time.time(); awake = [m for m in models if _rest.get(m, 0) < now]
    for model in awake or models:
        for attempt in (0, 1):
            try:
                text = call(model); last_model = model
                return text
            except EngineError as e:
                err = e
                if e.status in (401, 403) or (e.status == 400 and "key" in str(e).lower()):
                    raise
                if e.status == 429:  # quota used up: skip this model for an hour (daily limit) or a minute
                    _rest[model] = now + (3600 if "per day" in str(e).lower() else 60)
                if e.status in (500, 502, 503) and attempt == 0:
                    time.sleep(2); continue
            break
    raise err


def ask_gemini(question, hits, prediction, history=None, key=None) -> str:
    import requests

    key = key or secret("GEMINI_API_KEY")
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in _history(history)]
    contents.append({"role": "user", "parts": [{"text": _prompt(question, hits, prediction)}]})

    def call(model):
        # no temperature: Gemini 3.6 and later ignore it and newer ones will refuse it; thinking counts towards the output limit
        r = requests.post(f"{_GEMINI_URL}/models/{model}:generateContent", headers={"x-goog-api-key": key},
                          json={"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": contents,
                                "generationConfig": {"maxOutputTokens": 8192}}, timeout=120)
        _check(r); cand = (r.json().get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        return _finished(text, cand.get("finishReason") == "MAX_TOKENS", model)
    return _first_working(_models("gemini", key), call)


def ask_groq(question, hits, prediction, history=None, key=None) -> str:
    import requests

    key = key or secret("GROQ_API_KEY")
    msgs = [{"role": "system", "content": SYSTEM}] + _history(history) + \
        [{"role": "user", "content": _prompt(question, hits, prediction)}]

    def call(model):
        body = {"model": model, "messages": msgs, "temperature": 0.3, "max_completion_tokens": 3000}
        if "gpt-oss" in model:
            body |= {"reasoning_effort": "low", "include_reasoning": False}
        elif model.startswith("qwen/"):
            body |= {"reasoning_effort": "none"}
        r = requests.post(f"{_GROQ_URL}/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=90)
        _check(r); c = r.json()["choices"][0]
        return _finished(c["message"].get("content") or "", c.get("finish_reason") == "length", model)
    return _first_working(_models("groq", key), call)


def _finished(text, cut, model):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise EngineError(204, f"{model} returned no text")
    return text + ("\n\n_(The answer was cut off. Ask again for a shorter one.)_" if cut else "")


def ask_ollama(question, hits, prediction, history=None, key=None) -> str:
    import requests

    host = secret("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    msgs = [{"role": "system", "content": SYSTEM}] + _history(history) + \
        [{"role": "user", "content": _prompt(question, hits, prediction)}]
    r = requests.post(f"{host}/api/chat", json={"model": secret("OLLAMA_MODEL", "llama3.2"), "messages": msgs,
                                                "stream": False, "options": {"temperature": 0.2, "num_ctx": 8192}}, timeout=300)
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
        raise EngineError(r.status_code, msg)


PROVIDERS = {"claude": ask_claude, "gemini": ask_gemini, "groq": ask_groq, "ollama": ask_ollama}


def generate(engine: str, question, hits, prediction=None, history=None, key=None) -> str:
    """Answer with the chosen engine. The free 'kb' engine (or no passages) answers extractively."""
    if DISTRESS.search(question):
        return DISTRESS_ANSWER  # never left to a language model
    provider = ENGINES.get(engine, ("kb",))[0]
    if provider == "kb" or not hits:
        return extractive_answer(hits)
    answer = clean_citations(PROVIDERS[provider](question, hits, prediction, history, key))
    if not _CLOSING.search(answer):  # some models forget the line they are told to end with
        answer += f"\n\n_{DISCLAIMER}_"
    return answer


DISTRESS = re.compile(r"kill(ing)? myself|suicid|end(ing)? my (own )?life|want(ed)? to die|wish i (was|were) dead|(don'?t|do not) want to (live|be alive)|"
                      r"no (reason|point) (to|in) liv|better off dead|hurt(ing)? myself|self[- ]harm|take my (own )?life", re.I)
DISTRESS_ANSWER = """**I'm really sorry you are feeling this way. Please talk to someone now; you don't have to carry this alone.**

- **India:** Tele-MANAS, call **14416** or 1-800-891-4416 (free, day and night, many languages)
- **US and Canada:** call or text **988**
- **UK and Ireland:** Samaritans, call **116 123**
- **Any other country:** find a local helpline at [findahelpline.com](https://findahelpline.com)

If you might act on these thoughts, call your emergency number now (112 in India and the EU, 911 in the US, 999 in the UK) or go to the nearest hospital.
If you can, stay with someone you trust. An app result is not a diagnosis, and a doctor can help with both the result and how you feel."""


def clean_citations(text: str) -> str:
    """One style for every engine: 【1†source】, [1, 2], [1-3] and [Passage 2] become [1], [1][2], [1][2][3] and [2]."""
    text = text.replace("\u2011", "-").replace("\u202f", " ").replace("\u00a0", " ")
    text = re.sub(r"【\s*(\d+)[^】]*】", r"[\1]", text); text = re.sub(r"\[(?:passage|source|ref\.?)s?\s+(\d+)\]", r"[\1]", text, flags=re.I)

    def split(m):
        out = []
        for part in re.split(r"\s*(?:,|;|and|&)\s*", m.group(1)):
            a, *b = [int(x) for x in re.findall(r"\d+", part)] or [0]; out += range(a, (b[0] if b and a < b[0] <= a + 10 else a) + 1)
        return "".join(f"[{n}]" for n in out if n)
    return re.sub(r"\[(\d+(?:\s*(?:,|;|and|&|-|–)\s*\d+)+)\]", split, text)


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


_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_EMB = None


def _support_embedder():
    global _EMB
    if _EMB is None:
        _EMB = load_embedder() or False
    return _EMB or None


_CLOSING = re.compile(r"[*_]*not (a )?(substitute for )?(professional )?medical advice[^\n]*", re.I)  # the closing line every AI answer must carry


# Sentences that state no medical fact: "this is a screening hint, not a diagnosis", "ask your doctor about ...", "the passages do not cover ..."
_GUIDANCE = re.compile(r"(screening hint|screening tool|research (demo|tool)|AI (prediction|result|screen(ing)?)).*(not|cannot|can.t|wrong|miss|replace)|"
                       r"(not|n.t) (contain|cover|provide|include|mention|address|have)|can only help with|"
                       r"(consult|speak|talk|discuss|ask|see|share|contact|reviewed by|evaluat|guidance|advice|consider|confirm)\b.{0,90}\b"
                       r"(doctor|clinician|specialist|professional|provider|physician|surgeon|team|pharmacist|[a-z]+ologist|dentist)", re.I)


def _numbers(text):
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)?", re.sub(r"\[\d+\]", "", text))}


def check_answer(answer: str, hits: list[tuple[Chunk, float]], embedder=None, context: str = "") -> dict:
    """Is each sentence of an answer backed by the passages it was given? A sentence counts as supported
    when most of its content words appear in the passages, or when it closely matches a passage sentence
    in meaning (WordLlama), and when every number in it stands in the passages too. It cannot see every mistake: a sentence that
    turns a passage around ("is" for "is not") uses the same words. On 344 sentences by Gemini it questions 26; of 20 invented claims it
    catches 19. Citations like [7] that point at no passage are reported too. Used to warn
    the user about unsupported sentences in LLM answers, and by tests/rag_eval.py."""
    body = _CLOSING.sub("", answer.replace(DISCLAIMER, ""))
    body = re.sub(r"[*_#>`]", " ", body)
    body = re.sub(r"(?m)^\s*(?:\d+[.)]|[-•])\s+", "", body)
    sents = [x.strip() for x in _SENT.split(body) if len(tokenize(re.sub(r"\[\d+\]", "", x))) >= 4]
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    bad = sorted(n for n in cited if not 1 <= n <= len(hits))
    if not sents:
        return {"supported_share": 1.0, "sentences": [], "bad_citations": bad}
    pas_tokens = set(t for c, _ in hits for t in tokenize(f"{c.heading} {c.text}"))
    pas_sents = [x.strip() for c, _ in hits for x in _SENT.split(c.text) if len(tokenize(x)) >= 3]
    emb = embedder if embedder is not None else _support_embedder()
    dense = None
    if emb is not None and pas_sents:
        a = np.asarray(emb.embed(sents), np.float32); b = np.asarray(emb.embed(pas_sents), np.float32)
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8; b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
        dense = (a @ b.T).max(1)
    out = []
    known = _numbers(" ".join(f"{c.heading} {c.text}" for c, _ in hits) + " " + context)
    for i, x in enumerate(sents):
        toks = set(tokenize(re.sub(r"\[\d+\]", "", x)))
        lexical = len(toks & pas_tokens) / max(1, len(toks))
        near = 0.0 if dense is None else dense[i]
        ok = (lexical >= 0.6 or near >= 0.8 or (lexical >= 0.35 and near >= 0.65) or bool(_GUIDANCE.search(x))) and _numbers(x) <= known
        out.append((x, bool(ok)))
    return {"supported_share": sum(ok for _, ok in out) / len(out), "sentences": out, "bad_citations": bad}


def sources_md(hits: list[tuple[Chunk, float]], answer: str | None = None) -> str:
    """Numbered sources; with an AI-written answer only the passages it cites."""
    lines, seen = [], set(); cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer or "")}
    for i, (c, _) in enumerate(hits, 1):
        if answer is not None and i not in cited:
            continue
        links = ", ".join(f"[{n}]({u})" for n, u in c.sources if u not in seen)
        seen.update(u for _, u in c.sources)
        lines.append(f"{i}. *{c.doc_title} — {c.heading}*" + (f": {links}" if links else ""))
    return "\n".join(lines)
