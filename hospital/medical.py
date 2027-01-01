"""Medical questions in the assistant: which organ and condition a question is about, follow-up questions, and the answer itself.

The answer is quoted from knowledge/*.md, or written from it by the AI service that the user chose. No Streamlit in here, so it can be tested alone."""
import re

import rag
from hospital.departments import TESTS, test_name
from hospital.desk import in_english, rx, topic_of
from hospital.store import DECISIONS

FOLLOW = rx(r"^(and|but|ok(ay)?|so|what about|how about|and what about)\b")
VERSUS = rx(r"\bdiffer(ence|ent|s)?\b|\bversus\b|\bvs\b|\bcompared?\b|\bor\b")
OTHER_SCRIPT = re.compile(r"[\u0590-\u0DFF\u0E00-\u0FFF\u3040-\u9FFF\uAC00-\uD7AF\u0400-\u04FF]")
ASPECT_WORDS = {"What this result means": "what does it mean", "Why it happens: causes and risk factors": "causes and risk factors", "Symptoms to watch for": "symptoms",
                "Recommended next steps": "treatment and next steps", "How to take care": "self-care and prevention", "Who to consult": "which doctor to consult"}
MORE = [("What are the symptoms?", rx(r"symptom|sign\b|signs\b")), ("Why does it happen?", rx(r"\bwhy\b|cause|risk")), ("What are the next steps?", rx(r"next|treat|test")),
        ("Can it be cured?", rag.OUTLOOK), ("Which doctor treats it?", rx(r"doctor|specialist|consult"))]
NO_TEXT = ("I have no checked text about that, so I won't guess. I can help with causes, symptoms, tests, treatment, outlook, side effects, costs in India and which doctor to see, "
           "for the brain, lungs, kidneys, breast, skin, mouth and bowel. For anything else, please ask a doctor.")


def conditions(question, topic=None):
    """Every condition that a question names: [(module, class)]."""
    q = question.lower(); out = []
    for (m, cls), tags in rag.CLASS_TAGS.items():
        names = [cls.lower()] + [t for t in tags if t not in ("malignant", "normal", "benign", "tumor")]
        if (topic is None or m == topic) and cls not in ("Normal", "No tumor", "Benign tissue") and any(re.search(rf"\b{re.escape(n)}", q) for n in names):
            out.append((m, cls))
    return out


def topic_for(question, kb, before=None):
    """The test a question is about. Returns (module or None, sure): None with sure=False means: ask the user."""
    keys = topic_of(question)
    if keys:
        return (before if before and before.split("_")[0] == keys[0].split("_")[0] else keys[0]), True
    named = [m for m, _ in conditions(question)]
    if before:
        return (before if before in named or len(set(named)) != 1 else named[0]), True
    if len(set(named)) == 1:
        return named[0], True
    if kb._plain_aspect(question):
        return None, False
    hits = kb.search(question)
    if hits and "all" not in hits[0][0].modules:
        return hits[0][0].modules[0], True
    return None, True  # general advice, or nothing found


def rewrite(question, kb, topic, cls, previous):
    """(question to search with, condition): "and the symptoms?" and "what about meningioma?" get what they leave out from the chat so far."""
    named = [c for m, c in conditions(question, topic)]; cls = named[0] if named else cls; q = question
    if previous and len(question.split()) <= 7 and (FOLLOW.search(question) or len(question.split()) <= 2):
        mine = next((lab for lab, _, pat in rag.ASPECTS[1:] if re.search(pat, question, re.I)), None)
        theirs = "can it be cured" if rag.OUTLOOK.search(previous) else next((ASPECT_WORDS[lab] for lab, _, pat in reversed(rag.ASPECTS) if re.search(pat, previous, re.I)), None)
        if not mine and theirs and not rag.OUTLOOK.search(question) and (named or topic_of(question)):
            q = f"{question} {theirs}"
    return q, cls


def find(question, kb, topic, cls, everything=False):
    """The passages for a question. everything: for an AI service, which can read the whole topic."""
    pair = conditions(question, topic)
    if topic and re.search(r"\bbenign\b", question, re.I) and re.search(r"\b(malignant|cancer)", question, re.I):
        pair = [(topic, c) for m, c in rag.CLASS_TAGS if m == topic and c in ("Benign", "Malignant")]
    if len(pair) > 1 and VERSUS.search(question) and not everything:
        both = [dict(kb.explain(m, c)).get(rag.ASPECTS[0][0]) for m, c in pair[:2]]
        if all(both) and both[0] is not both[1]:
            return [(c, 1.0) for c in both]
    return (kb.context if everything and topic else kb.search)(question, topic, cls)


def highlight(text, question, kb):
    """Bold the sentence that answers the question best, when one clearly stands out."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    if kb.reader is None or len(parts) < 3 or "**" in text:
        return text
    score = kb.reader.score(question, parts); best = int(score.argmax())
    if score[best] > -4 and len(parts[best]) < 330:
        parts[best] = f"**{parts[best]}**"
    return " ".join(parts)


def whole(question, heading):
    """A question like "what are the symptoms?" is answered by the whole section, so no sentence stands out."""
    return any(re.search(q, question, re.I) and re.search(h, heading, re.I) for lab, h, q in rag.ASPECTS[1:5])


def quote(question, hits, kb):
    """Free answer: the passage in full with its key sentence in bold, and a second one only when it is nearly as relevant."""
    (top, s0), rest = hits[0], hits[1:]; urgent = rag.URGENT.search(question)
    out = [f"##### {top.heading}\n{top.text if urgent or whole(question, top.heading) else highlight(top.text, question, kb)} [1]"]
    for j, (c, s) in enumerate(rest, 2):
        if s >= 0.85 * s0:
            out.append(f"##### {c.heading}\n{c.text} [{j}]"); break
    return "\n\n".join(out)


def answer(question, kb, *, scan=None, memory=None, engine="", key=None, ready=False, clean=lambda q: q, safe=str, history=()):
    """-> {"content", "sources", "hits", "written", "error", "ask"}; memory (topic, cls, last question) is updated for follow-up questions.
    ask = the list of tests to choose from when nobody can know which one is meant. clean takes names out before anything is sent, safe shows typed text as it is."""
    memory = {} if memory is None else memory; out = {"content": "", "sources": "", "hits": [], "written": False, "error": "", "ask": []}
    if rag.DISTRESS.search(question):
        return out | {"content": rag.DISTRESS_ANSWER}
    if OTHER_SCRIPT.search(question):  # names in it could not be taken out, and the answer could not be checked against the text
        return out | {"content": "Please ask in English, or type simple Hindi with English letters, such as *brain tumor ka ilaj kya hai*. I can't read other scripts yet."}
    note = ""; typed, question = question, in_english(question)
    if scan:
        topic, cls, sure = scan["module"], scan["pred"], True; general = kb._plain_aspect(question) and not conditions(question, topic)
        if scan.get("decision") == DECISIONS[1]:  # text about a wrong answer would mislead
            if general:
                return out | {"content": f"{scan['signed_by']} disagreed with the AI here, so text about the AI's answer would mislead. The doctor's diagnosis is **{safe(scan['diagnosis'])}**. "
                                         "Name the condition in your question and I'll look it up."}
            cls = None
        elif scan["unsure"] and general:
            note = f"The AI is not sure about this scan. This is about its best guess, {scan['pred']}.\n\n"
    else:
        topic, sure = topic_for(question, kb, memory.get("topic")); cls = memory.get("cls") if topic == memory.get("topic") else None
        if not sure:
            return out | {"content": "Which test or organ do you mean?", "ask": list(TESTS)}
    q, cls = rewrite(question, kb, topic, cls, memory.get("question"))
    hits = find(q, kb, topic, cls); memory.update(question=question)
    if topic and not scan:
        memory.update(topic=topic, cls=cls)
    if ready and hits:
        wide = find(q, kb, topic, cls, everything=True) or hits
        about = f"{test_name(topic)}: {scan['pred']} ({scan['result']['confidence']:.0%} calibrated confidence{'; the model is NOT SURE' if scan['unsure'] else ''})" if scan and cls else None
        try:
            text = rag.generate(engine, clean(typed), wide, about, history, key)
            return out | {"content": rag._CLOSING.sub("", text.replace(f"_{rag.DISCLAIMER}_", "")).strip(), "sources": rag.sources_md(wide, text) or rag.sources_md(hits[:3]), "hits": wide, "written": True}
        except Exception as e:
            out["error"] = f"{rag.why_failed(e)} This answer comes from our medical text instead."
    if not hits:
        return out | {"content": NO_TEXT}
    text = quote(q, hits, kb)
    return out | {"content": note + text, "sources": rag.sources_md(hits, text), "hits": hits}


def more(questions, scan=None):
    """Up to three follow-up questions that were not asked yet."""
    asked = " ".join(questions)
    return [q for q, p in MORE if not p.search(asked)][:3]
