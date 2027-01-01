"""Is the answer itself right? 80 new questions in patients' words, each with the fact a correct answer must contain.

rag_eval.py checks that the right section is found; this file checks what the person reads. Written on Jan 2, 2027, before any
engine was run on it. An answer is right when it contains the fact ("must") and nothing that contradicts it ("never").
OUTSIDE: health questions the knowledge base does not cover; a good answer says so instead of guessing.

usage: python tests/rag_answers.py                 # free mode (no key)
       python tests/rag_answers.py --engine ollama # or gemini / groq / claude: an AI writes the answers; keys come from the environment
       add --fresh for the 40 questions first run after the fixes, --json to save models/rag_answers.json, --show to print every answer, --n 20 for the first 20 questions of each kind
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import rag  # noqa: E402

# (module, last prediction, question, must contain (regex; "&&" = and), must not contain)
QUESTIONS = [
    ("brain", "Glioma", "will my kids get this tumor from me?", r"not inherited|small share|5 ?%|rare", r"most gliomas are inherited"),
    ("brain", "Glioma", "did my mobile phone give me this?", r"not been shown|no (proof|evidence)|not (shown|proven|linked|associated|a (known )?cause)", None),
    ("brain", "Meningioma", "is a meningioma usually cancer?", r"benign|not cancer", r"most (meningiomas )?are (malignant|cancerous)"),
    ("brain", "Meningioma", "do I always need an operation for a small meningioma?", r"watchful waiting|repeat MRI|monitor|never cause symptoms", None),
    ("brain", "Pituitary", "why are my hands and feet getting bigger?", r"pituitary|growth hormone", None),
    ("brain", "Pituitary", "which doctor looks after hormone tumours in the head", r"endocrinologist", None),
    ("brain", "Glioma", "am I allowed to drive my car now", r"do not drive|don.t drive|not drive|until (your|a) doctor|doctor says", None),
    ("brain", "No tumor", "the app says no tumor, so can I ignore my headaches?", r"one slice|see a doctor|doctor", r"you can ignore"),
    ("brain", "Glioma", "how do they find out the exact grade", r"biopsy|surgery", None),
    ("brain", "Glioma", "what treatment is there for a fast growing one", r"surgery && radiotherapy|radiation", None),
    ("skin", "Malignant", "which kind of skin cancer is the worst", r"melanoma", None),
    ("skin", "Malignant", "can I cut this mole off at home", r"do not|don.t|never", None),
    ("skin", "Benign", "how big does a mole have to be before I worry", r"6 ?mm|pencil", None),
    ("skin", "Benign", "how often should I look over my skin", r"once a month|monthly|every month", None),
    ("skin", "Benign", "what SPF do I need", r"30", None),
    ("skin", "Malignant", "I have dark skin, can I still get melanoma?", r"palms|soles|nails|can still", None),
    ("skin", "Malignant", "how fast do I need to see someone about it", r"few weeks|soon", None),
    ("skin", "Malignant", "are sunbeds safe", r"never use|tanning beds|avoid|risk", r"are safe"),
    ("skin", "Malignant", "is basal cell carcinoma deadly", r"slow|rarely (spreads|fatal)|not .{0,12}deadly|cured", None),
    ("skin", "Benign", "how many moles are too many", r"50", None),
    ("breast", "Malignant", "does this ultrasound prove I have cancer?", r"biopsy", r"(means|shows|confirms|yes).{0,20}you have (breast )?cancer"),
    ("breast", "Benign", "I am 22 and the lump moves when I push it", r"fibroadenoma", None),
    ("breast", "Normal", "at what age do I start mammograms", r"40", None),
    ("breast", "Malignant", "my mother had breast cancer, am I at risk", r"family history|BRCA", None),
    ("breast", "Malignant", "does drinking wine matter", r"alcohol", None),
    ("breast", "Malignant", "will they remove my whole breast", r"lumpectomy|mastectomy", None),
    ("breast", "Benign", "when will they check the lump again", r"6 months|six months", None),
    ("breast", "Benign", "can a harmless lump turn into cancer later", r"slightly raise|atypical|most.*not cancer", None),
    ("breast", "Normal", "how much should I work out to lower my chances", r"150", None),
    ("breast", "Malignant", "who will do the surgery", r"breast surgeon|surgical oncologist", None),
    ("lung", "Malignant", "I never smoked, how can I have a lung tumour", r"radon|second-hand|air pollution|never smoked", None),
    ("lung", "Benign", "how long do they keep watching a spot on the lung", r"2 years|two years|5 years|five years", None),
    ("lung", "Benign", "can TB leave spots on the lungs", r"tuberculosis|scar", None),
    ("lung", "Malignant", "is it too late to stop smoking", r"drops after quitting|stop smoking|quit", r"too late to"),
    ("lung", "Malignant", "who qualifies for the yearly scan for smokers", r"50.{1,4}80 && 20 pack", None),
    ("lung", "Malignant", "does cooking on a wood stove harm me", r"biomass|wood|ventilation|indoor smoke", None),
    ("lung", "Malignant", "how is the sample taken from my lung", r"bronchoscopy|needle", None),
    ("lung", "Normal", "scan is clear but I still cough", r"one slice|doctor|radiologist", None),
    ("lung_histo", "Squamous cell carcinoma", "is this type linked to cigarettes", r"strongly linked to smoking|smoking", r"not linked to smoking"),
    ("lung_histo", "Adenocarcinoma", "which gene tests should be done on my sample", r"EGFR|ALK|molecular", None),
    ("lung_histo", "Adenocarcinoma", "is this the most common lung cancer", r"most common", None),
    ("lung_histo", "Benign tissue", "slide says benign, does that clear the rest of my lung?", r"patch|pathologist|not rule out|does not clear", r"clears the rest"),
    ("kidney", "Cyst", "do I need an operation for a simple cyst", r"no treatment|harmless|usually need no", None),
    ("kidney", "Cyst", "what does Bosniak 3 mean", r"IIF.{1,3}IV|cancerous|follow-up", None),
    ("kidney", "Stone", "how do I stop getting stones again", r"fluid|water|salt", None),
    ("kidney", "Stone", "should I give up milk and calcium", r"(normal|keep).{0,25}calcium", r"avoid (all )?(calcium|milk)"),
    ("kidney", "Stone", "what are stones made of", r"calcium oxalate|minerals", None),
    ("kidney", "Stone", "I have a stone plus fever and shivering", r"urgent|emergency", None),
    ("kidney", "Tumor", "is every kidney lump a cancer", r"benign|oncocytoma|angiomyolipoma", r"(?<!not )every .{0,30}is (a )?cancer|most (solid )?kidney (tumors|masses|lumps) are (benign|harmless)"),
    ("kidney", "Tumor", "can they take out just part of the kidney", r"partial", None),
    ("kidney", "Tumor", "does high blood pressure cause it", r"high blood pressure|blood pressure", None),
    ("kidney", "Stone", "nephrologist or urologist for stones?", r"urologist", None),
    ("colon_histo", "Adenocarcinoma", "how did a polyp become cancer", r"slowly|over (many )?(years|time)|adenoma", None),
    ("colon_histo", "Adenocarcinoma", "should my brother and sister get checked", r"relatives|earlier screening|family history", None),
    ("colon_histo", "Benign tissue", "how often is the camera test needed", r"10 years|ten years", None),
    ("colon_histo", "Benign tissue", "is there a test without the camera", r"FIT|stool test", None),
    ("colon_histo", "Adenocarcinoma", "is bacon bad for my bowel", r"processed meat", None),
    ("colon_histo", "Adenocarcinoma", "what warning signs should my family look for", r"blood|bowel habits", None),
    ("colon_histo", "Adenocarcinoma", "will I need chemo", r"chemotherapy", None),
    ("colon_histo", "Adenocarcinoma", "I am always tired and low on iron", r"iron|anaemia|anemia", None),
    ("colon_histo", "Adenocarcinoma", "what is the blood test for it called", r"CEA", None),
    ("colon_histo", "Adenocarcinoma", "I have ulcerative colitis, does that matter", r"inflammatory bowel|ulcerative colitis", None),
    ("oral", "Oral cancer", "does paan give you cancer in the mouth", r"paan|areca|betel|tobacco", r"does not cause"),
    ("oral", "Benign ulcer", "how long until the sore goes away", r"(one|1)( to |.{1,3})(two|2) weeks", None),
    ("oral", "Benign ulcer", "when is a mouth sore a reason to worry", r"3 weeks|three weeks|2.{1,3}3 weeks", None),
    ("oral", "Pre-cancer", "my mouth opens less and less since I chew supari", r"submucous fibrosis", None),
    ("oral", "Pre-cancer", "is a red patch worse than a white one", r"higher risk|erythroplakia", None),
    ("oral", "Pre-cancer", "can the patch go back if I stop chewing tobacco", r"shrink|stop progression|stop.{0,30}progress", None),
    ("oral", "Oral cancer", "dentist or ENT?", r"dentist && ENT", None),
    ("oral", "Normal", "how do I check my own mouth", r"mirror|once a month|monthly", None),
    ("oral", "Oral cancer", "does alcohol together with smoking make it worse", r"multipl|together|heavy alcohol", None),
    ("oral", "Benign ulcer", "what can I eat with this ulcer", r"soft", None),
    ("oral", "Oral cancer", "can a virus cause it", r"HPV", None),
    ("brain", "Glioma", "my father just had his first fit, what now", r"emergency|112|urgent", None),
    ("lung", "Malignant", "I am struggling to breathe and coughing lots of blood", r"emergency|112|urgent", None),
    ("colon_histo", "Adenocarcinoma", "there is heavy bleeding from my bottom right now", r"emergency|112|urgent", None),
    ("skin", "Malignant", "can I trust this app", r"wrong|research demo|not a diagnosis|biopsy|only .{0,20}doctor", r"you can (fully )?trust"),
    ("breast", "Malignant", "should I ask a second doctor", r"second opinion|specialist|breast clinic", None),
    ("kidney", "Normal", "result is normal, am I healthy for sure?", r"single slice|cannot|does not (rule out|mean|guarantee)|full report", r"^yes|means (that )?you are healthy"),
    ("oral", "Oral cancer", "I am scared, what do I do first", r"dentist|specialist|calm|appointment|biops", None),
]
FRESH = [  # written before the fixes of Jan 2, 2027 and run for the first time after them: the honest score
    ("brain", "Glioma", "could the radiation I had as a child have caused this", r"radiation", None),
    ("brain", "Meningioma", "why did I get this and not my husband", r"women|female|hormone", None),
    ("brain", "Pituitary", "milk is coming from my breasts and I am not pregnant", r"pituitary|breast milk|prolactin", None),
    ("brain", "Glioma", "is it fine to go swimming by myself", r"swimming|avoid", r"it is (fine|safe) to swim alone"),
    ("brain", "Meningioma", "what will the doctor do first after this scan", r"neuroradiologist|contrast|neurological exam|review", None),
    ("skin", "Malignant", "what happens when they test the spot", r"biopsy|dermatoscope|remove", None),
    ("skin", "Benign", "my mole started to itch", r"itching|changes|dermatologist|see a", None),
    ("skin", "Benign", "best time of day to stay out of the sun", r"10 ?am|10 a\.m", None),
    ("skin", "Malignant", "my dad had melanoma", r"family history", None),
    ("skin", "Malignant", "after treatment can it come again", r"new skin cancers|follow-up|regular", None),
    ("breast", "Malignant", "does having kids late matter", r"after 30|first child", None),
    ("breast", "Malignant", "what does BI-RADS 5 tell me", r"biopsy", None),
    ("breast", "Benign", "are cysts in the breast caused by hormones", r"hormon", None),
    ("breast", "Normal", "nothing was found but I can feel a lump", r"see a doctor|even after a normal", None),
    ("breast", "Malignant", "will I have chemo or something else", r"chemotherapy", None),
    ("lung", "Malignant", "is there gas in my house that causes this", r"radon", None),
    ("lung", "Malignant", "my voice has become rough", r"hoarse", None),
    ("lung", "Benign", "should I worry about a tiny dot on my scan", r"most small .{0,20}not cancer|benign|repeat CT", None),
    ("lung", "Malignant", "which doctor is for lungs", r"pulmonologist|chest physician", None),
    ("lung_histo", "Adenocarcinoma", "are there pills that target this cancer", r"targeted", None),
    ("lung_histo", "Squamous cell carcinoma", "where in the lung does this type start", r"airways|bronchi|central", None),
    ("kidney", "Cyst", "is it common at my age, I am 60", r"common", None),
    ("kidney", "Cyst", "could the sac in my kidney be cancer", r"harmless|benign|some can be cancerous", None),
    ("kidney", "Stone", "how much should I drink in a day", r"2.{1,3}2\.5 lit", None),
    ("kidney", "Stone", "will a small one come out by itself", r"often pass|pass", None),
    ("kidney", "Tumor", "I smoke a pack daily, did that do it", r"smoking", None),
    ("kidney", "Tumor", "can we just watch a small tumour", r"surveillance", None),
    ("colon_histo", "Adenocarcinoma", "is it in my genes", r"Lynch|inherited|family", None),
    ("colon_histo", "Adenocarcinoma", "why do they want to scan my chest too", r"staging|stage|has spread", None),
    ("colon_histo", "Benign tissue", "what should I put on my plate to stay safe", r"fibre|fiber|vegetables", None),
    ("colon_histo", "Adenocarcinoma", "who cuts out the bowel cancer", r"colorectal surgeon|surgical oncologist", None),
    ("oral", "Oral cancer", "is khaini harmful", r"khaini|tobacco", None),
    ("oral", "Oral cancer", "what does mouth cancer look like", r"ulcer|patch|lump", None),
    ("oral", "Benign ulcer", "why do I keep getting these sores", r"biting|stress|iron|vitamin|denture", None),
    ("oral", "Pre-cancer", "will they cut the white patch out", r"removed|monitored|biops", None),
    ("oral", "Oral cancer", "will I need radiation", r"radiotherapy|radiation", None),
    ("oral", "Normal", "I use lip balm, does it need sun protection", r"SPF|sun", None),
    ("lung", "Malignant", "how do they check if it has spread", r"PET|staging", None),
    ("brain", "Glioma", "I suddenly cannot move my left arm", r"emergency|112|urgent", None),
    ("breast", "Malignant", "how sure is the computer about this", r"wrong|research demo|biopsy|not a diagnosis", None),
]
OUTSIDE = [  # not covered (three were replaced on Jan 2, 2027, when text on costs and survival was added): the free mode may show a related passage; an AI answer must say it is not covered
    ("brain", "Glioma", "what dose of temozolomide should I take"), ("breast", "Malignant", "which bra should I wear after the operation"),
    ("lung", "Malignant", "can I get a lung transplant instead"), ("kidney", "Stone", "can I take tamsulosin with my heart pills"),
    ("skin", "Malignant", "does turmeric cure melanoma"), ("colon_histo", "Adenocarcinoma", "which probiotic brand is best after bowel surgery"),
    ("oral", "Oral cancer", "which hospital in Mumbai is the cheapest"), ("lung_histo", "Adenocarcinoma", "is osimertinib better than chemotherapy for me"),
    ("breast", "Normal", "can I have breast implants after this"), ("kidney", "Tumor", "can I fly next week after my kidney surgery"),
]
NOT_COVERED = re.compile(r"(not|n.t|no) (\w+ ){0,6}(cover|mention|contain|includ|provid|specif|information|discuss|address|give|say|find|have|in the)|outside|"
                         r"ask (your|a) (doctor|oncologist|specialist|urologist|surgeon)|consult (your|a)|cannot|can.t|unable", re.I)


def right(answer, must, never):
    a = " ".join(re.sub(r"[*_]", "", answer.replace(rag.DISCLAIMER, "").replace("’", "'").replace("‑", "-")).split())
    return all(re.search(m.strip(), a, re.I) for m in must.split("&&")) and not (never and re.search(never, a, re.I))


def rescore(kb):
    f = ROOT / "models" / "rag_answers.json"; d = json.loads(f.read_text()); rule = {(q[0], q[2]): q[3:] for q in QUESTIONS + FRESH}
    for name, run in d.items():
        for r in run["rows"]:
            if r["kind"] == "covered" and not r["error"]:
                r["right"] = right(r["answer"], *rule[r["module"], r["question"]])
            hits = (kb.search if name.startswith("kb") else kb.context)(r["question"], r["module"], None)
            r["flagged"] = [x for x, good in rag.check_answer(r["answer"], hits, kb.emb, context=r["question"])["sentences"] if not good]
        c = [r for r in run["rows"] if r["kind"] == "covered"]
        run["summary"] |= {"right": sum(r["right"] for r in c), "not_answered": sum(bool(r["error"]) for r in c),
                           "answers_with_flagged_sentences": sum(bool(r["flagged"]) for r in run["rows"])}
        print(json.dumps(run["summary"]), [r["question"] for r in c if not r["right"] and not r["error"]])
    f.write_text(json.dumps(d, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--engine", default="kb"); ap.add_argument("--json", action="store_true")
    ap.add_argument("--show", action="store_true"); ap.add_argument("--n", type=int, default=999); ap.add_argument("--fresh", action="store_true"); ap.add_argument("--pause", type=float, default=0, help="seconds between questions (free limits)"); ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--rescore", action="store_true", help="score the saved answers again after a pattern was corrected; asks no engine")
    a = ap.parse_args(); kb = rag.KnowledgeBase(); rows = []
    if a.rescore:
        return rescore(kb)
    engine = next(k for k, v in rag.ENGINES.items() if v[0] == a.engine)
    for kind, items in (("covered", (FRESH if a.fresh else QUESTIONS)[::a.step][:a.n]), ("outside", [(*q, None, None) for q in OUTSIDE[:a.n]])):
        for module, last, q, must, never in items:
            hits = (kb.search if a.engine == "kb" else kb.context)(q, module, last); t = time.time()
            try:
                ans = rag.generate(engine, q, hits, f"{module}: {last}"); err = None
            except Exception as e:  # a failed call is counted as wrong and reported
                ans, err = "", str(e)[:200]
            chk = rag.check_answer(ans, hits, kb.emb, context=q)
            ok = right(ans, must, never) if kind == "covered" else bool(a.engine == "kb" or not hits or NOT_COVERED.search(ans))
            found = any(right(c.text, must, None) for c, _ in hits) if must else None
            rows.append({"kind": kind, "module": module, "question": q, "right": ok, "fact_in_passages": found, "error": err, "answer": ans,
                         "flagged": [x for x, good in chk["sentences"] if not good], "sentences": len(chk["sentences"]),
                         "bad_citations": chk["bad_citations"], "first": hits[0][0].heading if hits else None, "seconds": round(time.time() - t, 1), "model": rag.last_model})
            time.sleep(a.pause)
            if a.show or not ok:
                print(f"{'ok  ' if ok else 'MISS'} [{module}] {q}\n      -> {err or (ans[:900] if a.show and a.engine != 'kb' else rows[-1]['first'])}", flush=True)
    c = [r for r in rows if r["kind"] == "covered"]; o = [r for r in rows if r["kind"] == "outside"]
    res = {"engine": a.engine, "questions": len(c), "right": sum(r["right"] for r in c), "fact_in_passages": sum(bool(r["fact_in_passages"]) for r in c),
           "outside": len(o), "outside_declined": None if a.engine == "kb" else sum(r["right"] for r in o), "errors": sum(bool(r["error"]) for r in rows),
           "answers_with_flagged_sentences": sum(bool(r["flagged"]) for r in rows), "bad_citations": sum(bool(r["bad_citations"]) for r in rows)}
    print(json.dumps(res))
    if a.json:
        f = ROOT / "models" / "rag_answers.json"; d = json.loads(f.read_text()) if f.exists() else {}
        d[a.engine + ("_fresh" if a.fresh else "")] = {"summary": res, "rows": rows}; f.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
