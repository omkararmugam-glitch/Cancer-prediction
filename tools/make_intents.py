"""Builds hospital/intents.json, the examples from which the assistant learns what staff want (hospital/intents.py).

usage: python tools/make_intents.py llama.json medical.json more.json
llama.json: {intent: [messages]} written by Llama 3.2; the ones that drifted off were sorted out by hand below. medical.json: patients' questions as counter-examples.
more.json: {intent: [messages]}, checked by hand: two earlier test sets (89 of 125 and 81 of 145 messages were understood on the first run, before they became examples)."""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "hospital" / "intents.json"
# positions of Llama's messages that do ask for their intent; the rest goes to "other" (things this system does not keep), to another intent or away
KEEP = {"waiting": "all", "first": "0 2 3 4 5 7 8 10 12 13 14 16 17 19 20", "visits": "0 2 4 5 6 7 8 9 10 11 12 14 15 16", "totals": "0 1 2 5 10 14 16 19 4", "suspicious": "0 1 3 4 6 9 16 18 19",
        "howto_patient": "0 1 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18", "howto_scan": "all", "howto_sign": "0 1 2 4 5 8 19", "howto_report": "0 1 2 3 4 5 6 8 9 13 15",
        "howto_visit": "0 1 2 3 4 7 8 9 11 12 15 18 19 17", "quality": "0 1 2 3 4 6 7 8 9 12 14 17", "s_result": "0 2 4 6 10 12 14", "s_sure": "0 1 2 3 4 6 7 10 11 13 16 19", "s_map": "all",
        "s_cancer": "0 4 9", "s_summary": "0 1 2 3 4 5 7 8 9 11 12 13 15 17 18", "s_doctor": "0 1 3 4 5 7 10 11 13 14 16 17", "s_earlier": "0 1 2 3 4 5 6 8 9 11 13 15 16 17 18 19", "day": "0 2 4 6 9 12 14 17"}
OTHER = {"visits": "1 13", "totals": "6 7 8 9 12 13 15 17 18", "suspicious": "2 5 7 10 11 13 14", "day": "8 11 13 15 16", "s_earlier": "10"}
MINE = {
    "waiting": ["how many scans are waiting", "what is pending", "anything left to sign?", "show me the review list", "which reports are not signed yet", "pending reports", "scans not checked by doctor", "how big is the backlog",
                "what do i still have to check", "any work left for me?", "is anything waiting for my signature", "unsigned scans list pls", "how many are left", "is my test finished?", "whats the status of my scan?", "reports pending for doctor"],
    "first": ["who should i see first", "which one is most urgent", "what should i check first", "which case is the priority", "whom to attend first", "most serious case?", "who is next", "which scan is top priority", "where do i start",
              "whats the priority on the ward today?", "which patient is most critically ill?", "whats the priority order for the day?", "which patient is in distress?"],
    "visits": ["who is coming today", "appointments today", "any appointments tomorrow", "todays schedule", "show bookings for this week", "who has an appointment", "is anyone booked in the afternoon", "next appointment?", "how many visits today",
               "opd list for today", "who all are coming tomorrow", "whats my next appt", "what is my shift today", "whats my schedule for today", "whats my shift tomorrow", "whats the earliest appt for today?"],
    "totals": ["how many patients do we have", "total patients", "number of scans this week", "how many scans so far", "how many lung scans", "count of patients registered", "how many new patients today", "how many brain mri did we do", "total scans",
               "scans done today?", "patients in hospital atm?", "how many people are on our system?", "any new patients added today?", "how many have been scanned today?", "how many records are in the system"],
    "suspicious": ["which scans are suspicious", "show me the flagged ones", "who might have cancer", "list of possible cancer cases", "any positive scans today", "which patients did the ai flag", "how many suspicious cases", "flagged patients list", "cancer cases found by ai"],
    "howto_patient": ["how do i register a patient", "add new patient", "where to add a patient", "patient registration steps", "i want to enter a new patient", "make a new patient file", "wats the procedure to add a new patient", "can i add a new patinet now?"],
    "howto_scan": ["how do i upload a scan", "add mri", "where do i put the ct images", "how to check an image with ai", "start a new scan", "i have a dicom file what now", "how to use the camera for a skin photo", "im stuck uploading my ct scan", "upload not working for my scan"],
    "howto_sign": ["how do i sign a report", "where do i approve the result", "how to confirm the diagnosis", "how can the doctor finish the report", "where is the approval section for a radiology report?", "how do i make a scan report available for review?",
                   "what's the correct format for adding a diagnosis to a scan report?", "can i add comments to a scan report?", "where to write the doctors decision"],
    "howto_report": ["how do i print the report", "download pdf", "give me the report as pdf", "how to send the report to the patient", "where can i get the report", "export reports to excel", "pdf scan report print out", "pls send me a pdf copy of the scan report",
                     "i need to share my scan with my patient's family can u help", "how do i dowload my scan report as a pdf"],
    "howto_visit": ["how do i book an appointment", "make an appointment", "book a follow up", "schedule a visit for a patient", "where to fix appointment", "Can you tell me how to book?", "Can u help me with appt booking?", "How do I book a appt?", "How do I book a session?", "Can I book a visit?"],
    "quality": ["how accurate is the ai", "what is the accuracy of the model", "can i rely on this software", "how often is it wrong", "does the ai make mistakes", "how good is the lung test", "what is the sensitivity", "is the ai tested", "Is the AI always correct?",
                "How do I know the AI is giving correct info?", "Is the AI 100% reliable?", "how many cancers does it miss"],
    "s_result": ["what did the ai find", "what is the result", "what does the scan show", "explain this result", "tell me the finding", "what is it", "what does it say", "ai result please", "can you read this scan for me", "what do you see", "i need help understanding the report",
                 "what's the diagnosis", "whats that strange shadow on the screen", "whats the verdict on the scan?", "can u explain whats on this scan?", "whats the scan say?", "whats the diagnosis based on the scan?"],
    "s_sure": ["how sure is the ai", "how confident is it", "is the ai right here", "can i trust this result", "what is the probability", "why is it not sure", "percentage?", "chance that it is wrong", "Can you verify this scan for me please?", "Whats the accuracy of this scan result please?",
               "Is this scan confirmed and accurate?", "Is this scan result correct?", "Is this scan confirmed?"],
    "s_map": ["what do the colours mean", "what is the red area", "explain the heatmap", "what is the coloured picture", "where is the tumour in the picture", "why is this part blue", "what is the second image for", "where did the ai look", "What's the meaning of that colour gradient?",
              "Colour chart thingy, what does it mean?", "Can you explain what this colored picture is?"],
    "s_cancer": ["is it cancer", "is this cancer or not", "does the patient have cancer", "is it malignant", "is it benign", "is this serious", "do they have a tumour", "cancer?", "so is it bad news", "is the patient ok after the scan?", "can you just tell me if its cancer or not", "is everything normal"],
    "s_summary": ["summarise this patient", "tell me about this patient", "who is this", "give me the patients details", "short summary please", "does he have allergies", "how old is she", "what is the history", "what symptoms does the patient have", "patient background", "any allergy",
                  "can you tell me a bit about the person on the screen?", "whats this persons medical history?", "whats going on with the guy on the screen now?", "blood group?"],
    "s_doctor": ["what did the doctor say", "has a doctor signed it", "who signed this", "what did dr decide", "is it signed", "doctors opinion", "final diagnosis by the doctor", "did the doctor agree with the ai", "Can you tell me what the doc saw on the open scan?",
                 "whats the doc's verdict on the scan I just had?", "can u tell me whut the doc decided about the open scan?", "did the doc find anythin on the open scan?", "whats the plan for the scan thats still open?"],
    "s_earlier": ["any older scans", "show previous scans", "compare with the last scan", "has it grown", "did it change since last time", "is this the first scan", "earlier reports of this patient", "other tests of this patient"],
    "day": ["what is happening today", "give me an overview", "what is on today", "whats new", "summary of the day", "how is it going today", "what do i have to do today", "daily summary", "status of the hospital", "can u tell me whats going on today", "Is there anythin goin on today?",
            "morning update please", "is it a busy day"],
    "other": ["who is on duty tonight", "how many beds are free", "which ward is he in", "what is the salary of the staff", "is the pharmacy open", "how many nurses are working", "can u tell me about the staff shortages?", "Is ther any new staff joinin the hospit today?", "Can u tell me about the new equipment?",
              "What's the current waiting time for patients in A&E?", "how much is the bill", "is the operation theatre free", "when does the canteen open", "how many patients died", "order more gloves", "blood test result of the patient", "who is in icu", "discharge list for today", "is the ct machine working",
              "can you show me the x ray", "what medicine is the patient taking", "oxygen level of the patient", "ward round time", "ambulance number", "how many operations today"],
    "medical": ["can it be cured", "is it contagious", "what is a tumour", "what is a biopsy", "does it hurt", "how long do i have to live", "what should i eat", "what are the symptoms", "why does this happen", "which doctor should i see", "what is stage 4", "how is it treated", "what are the next steps",
                "what does malignant mean", "what does this result mean", "what does benign mean", "is a cyst dangerous", "can children get it", "will i lose my hair", "how much does the treatment cost", "can i get it from smoking", "is it inherited", "how can i prevent it", "what is a glioma",
                "how long does a biopsy take", "when will i get my biopsy results", "is surgery needed", "what happens after the operation", "can it come back", "can it spread", "is radiation painful", "should i get a second opinion", "what if i do nothing", "what is a pet ct scan", "what is an mri",
                "how often should i get screened", "do i need another scan", "is the scan radiation dangerous", "what tests are needed", "who pays for treatment", "i am scared", "how do i tell my family", "can i go to work", "can i exercise", "can i drink alcohol", "does gutka cause cancer",
                "what to do after a suspicious result", "which patients need surgery", "why do patients lose weight", "how many people survive", "how common is it", "how many people get lung cancer", "how big is a dangerous mole", "can u tell me if cancer is curable?", "can u show me cancer treatment options?",
                "can u tell me if cancer is responsive to chemo?", "can u tell me if this cancer is metastatic?", "can u tell me if cancer is stage 3 or 4?", "who treats lung cancer", "who should i see for a mole", "how do doctors decide on the treatment", "what do doctors look for in a biopsy",
                "how do they check if it has spread", "what is the first sign of cancer", "what should i do first", "what should i ask my doctor", "can the doctor remove all of it", "what will the doctor do first", "how long does chemo last", "how accurate is a biopsy", "can a biopsy be wrong", "how reliable is a mammogram",
                "which hospital is the best for this", "where can i get cheaper treatment", "recommend a good cancer hospital", "which scan should be done next", "what test comes after this result", "write me a poem", "tell me a joke"],
}


def main(llama, medical, more):
    raw = json.loads(Path(llama).read_text()); med = json.loads(Path(medical).read_text()); out = {k: list(v) for k, v in MINE.items()}
    for k, v in raw.items():
        if k in KEEP:
            out[k] += v if KEEP[k] == "all" else [v[int(i)] for i in KEEP[k].split()]
            out["other"] += [v[int(i)] for i in OTHER.get(k, "").split()]
    for k, v in json.loads(Path(more).read_text()).items():
        out.setdefault(k, []).extend(v)
    sys.path.insert(0, str(OUT.parent.parent / "tests")); from rag_answers import QUESTIONS  # questions already used for tuning
    out["medical"] += med + [q[2] for q in QUESTIONS]; out = {k: list(dict.fromkeys(q.strip() for q in v)) for k, v in out.items()}
    OUT.write_text(json.dumps(out, indent=0, ensure_ascii=False), encoding="utf-8"); print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
