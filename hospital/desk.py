"""The assistant's own answers: greetings, how to use the system, and questions about the hospital's records.

They are looked up, not written by an AI: exact, free, and nothing leaves this computer. Each role gets only what it may see.
answer() returns None when the question is a medical one; the knowledge base or the chosen AI service answers those."""
import re
from dataclasses import dataclass, field
from datetime import timedelta

import rag
from hospital.departments import TESTS, test_name
from hospital.store import SIGNED, WAITING, patient_code, scan_code


@dataclass
class Reply:
    text: str
    links: list = field(default_factory=list)  # (words on the button, page, state), for state.goto
    patient: int | None = None  # whom the answer is about, for "when is her appointment?"
    ask: list = field(default_factory=list)  # questions to choose from, when the wish was not clear


def rx(pattern):
    return re.compile(pattern, re.I)


# ------------------------------------------------ Hindi typed in Latin letters ("aaj kaun aayega")
HINDI = {w: en for en, words in {
    "today": "aaj", "tomorrow": "kal", "now": "abhi", "how many": "kitne kitni", "how much": "kitna", "who": "kaun kon", "which": "kaunsa kaunsi konsa konsi", "what": "kya", "how": "kaise kese", "when": "kab", "where": "kahan kaha",
    "why": "kyu kyun kyon", "patient": "mareez marij mariz", "show": "dikhao dikhaiye dikhana", "tell": "batao bataiye batana", "coming": "aayega aayegi aayenge aaya aaye aane aa", "first": "pehle pahle", "most": "sabse", "urgent": "zaruri jaruri",
    "pending": "baki baaki", "new": "naya naye nayi", "symptoms": "lakshan lakshn", "treatment": "ilaj ilaaj", "causes": "karan kaaran", "medicine": "dawa dawai", "eat": "khana khaye khaana", "cost": "kharcha kharch", "money": "paisa paise",
    "prevent": "bache bachein bachav bachna", "cured": "theek thik", "disease": "bimari beemari", "lung": "fefde fefdo phephde", "kidney": "gurda gurde", "mouth": "muh munh", "brain": "dimag", "skin": "chamdi twacha", "stone": "pathri", "lump": "gaanth ganth",
    "blood": "khoon", "cough": "khansi", "pain": "dard", "dangerous": "khatarnak", "and": "aur", "not": "nahi nahin",
    "": "ki ka ke ko hai hain ho hota hoti hote se me mein par liye kare karein karu karna karni kar sakta sakti sakte hoga hogi rahe raha rahi hua hue koi sir ji"}.items() for w in words.split()}
NOT_ONLY_HINDI = {"me", "par", "hue", "sir", "aa", "se", "ho"}


def in_english(q):
    """Word for word, which is enough to recognise what is asked. Plain English text stays as it is."""
    words = re.findall(r"[a-z]+", q.lower())
    if sum(w in HINDI and w not in NOT_ONLY_HINDI for w in words) < 2:
        return q
    q = re.sub(r"[A-Za-z]+", lambda m: HINDI.get(m[0].lower(), m[0]), q)
    return " ".join(q.split())


# ------------------------------------------------ small talk
HELLO = rx(r"^(hi+|hey+|hello+|hola|namaste|namaskar|good (morning|afternoon|evening)|greetings)( there| doctor| assistant| oncovision)*$")
THANKS = rx(r"^(ok(ay)?[, ]+|great[, ]+|perfect[, ]+)*(thanks?( you)?( (so|very) much| a lot)?|thank u|thx|ty|dhanyavaad|shukriya)( for (your|the) help)?$")
FINE = rx(r"^(ok(ay)?|fine|great|good|nice|cool|perfect|got it|understood|alright|yes|no|sure|hmm+)$")
BYE = rx(r"^(good ?bye|bye+( bye)?|see (you|ya)( later)?|good ?night)$")
WHO = rx(r"^(who|what) are you$|your name|are you (a |an )?(real |human|robot|bot|ai\b|person|doctor|chat ?gpt|nurse)|who (made|built|created) you")
ABLE = rx(r"^help( me)?$|what (can|could|do) you (do|help|know|answer)|how (can|do) you help|what (can|should|could) i ask|what (questions|things) can")

# ------------------------------------------------ how do I ...? (question, answer, button, page, the right that is needed)
HOW = rx(r"\bhow (do|can|should|to|would|does (one|a|the))\b|\bwhere (do|can|is|are|to)\b|\bwhat is the way\b|\bsteps? (to|for)\b|\bi (want|need|would like) to\b|\bhelp( me)?\b|\bbuttons?\b|\btabs?\b|\bclick|\btrouble\b|\bcan'?t find\b|\bprocedure\b|\bprocess\b|\bworkflow\b|\bwalk me\b|\bguide me\b|\bstuck\b|\b(is there|what is|what's) (a|the) (way|link|option|menu)\b|\btrying to\b|\btutorial\b|\bguide (on|for|to)\b|\bcan (i|we|you)\b.{0,12}\b(add|register|create|book|sign|change|delete|remove|download|upload|print|export|schedule|make|send|share)\b|\bkaise\b|^(please |can you |could you )?(add|register|create|book|sign|change|delete|remove|download|upload|print|export|schedule|make|open|new)\b")
GUIDE = [
    (r"(book|make|schedule|fix|create|generate|add|arrange|new|manage|enter)\w*\b.{0,45}\b(appointments?|appts?|visits?|follow-?ups?|time slot|consult\w*)\b", "**Book an appointment:** open *Appointments*, choose the patient, department, day and time, and press **Book**.", "Open Appointments", "visits", "visits"),
    (r"(cancel|resched|move|mark|change)\b.{0,30}\b(appointment|visit|arrived|patient has)", "**Change an appointment:** open *Appointments* and set its status: booked, arrived, done or cancelled.", "Open Appointments", "visits", "visits"),
    (r"(add|register|enrol|create|new|enter|admit)\b.{0,25}\bpatient|patient.{0,15}(registration|registered)", "**Register a patient:** open *Patients* and press **Register patient**. Ask whether AI software may read the images, and tick the box. "
     "Name, sex and year of birth are the most important fields.", "Open Patients", "patients", "patients"),
    (r"(edit|change|update|correct)\b.{0,30}\b(patient(?! (has )?(arrived|status))|phone|address|details|allerg|name|age)", "**Change a patient's details:** open the patient under *Patients* and press **Change details**.", "Open Patients", "patients", "patients"),
    (r"(delete|remove|erase)\b.{0,25}\b(patient|record|scan)", "**Delete a patient:** only an administrator can do this. Open the patient under *Patients* and press **Delete patient**. All scans, reports and appointments of that patient go too, and this can't be undone.",
     "Open Patients", "patients", "patients"),
    (r"(change|edit|correct|undo|withdraw|wrong|set)\b(?!.*\b(appointment|visit)).{0,25}\b(decision|signature|signed|diagnosis|status)", "**Change a signed decision:** open the scan and use **Change the decision** under *Doctor's decision*. The earlier decision stays in the history.", "Open Review list", "review", "results"),
    (r"\bsign(ing)?\b(?! (up|in|out|of|that))|\bfinali[sz]\w+|\bmark\b.{0,20}\bsigned\b|\bsubmit\b.{0,20}\breport|\b(approve|confirm|review)\b.{0,15}\b(scan|report|result|case)", "**Sign a scan:** open it in the *Review list*, choose whether you agree with the AI, write the diagnosis or next step, and press **Sign**. "
     "Only a doctor can sign. Until then the report says *draft*.", "Open Review list", "review", "results"),
    (r"\b(pdf|csv|excel|spreadsheet|export)\b|(download|print|get|give|send|share|find|make|create|copy)\b.{0,25}\breports?\b", "**Get a report:** open the scan and press **Download PDF report**. The *Reports* page lists all scans and has an export as a table (CSV).", "Open Reports", "reports", "reports"),
    (r"dicom|\.dcm|how many (slices|images|pictures) (should|do|can|must)|(add|upload|take|make|start|do (a|an|the|another|new)|run|read|analy[sz]e|new|create|submit|scan)\b.{0,25}\b(scan|image|picture|photo|slice|mri|ct|x-?ray|ultrasound|slide|test|file)s?\b",
     "**Read a new scan:** open *New scan*, choose the patient and the test, and add the images (JPG, PNG or DICOM, or the camera for skin and mouth photos). For a CT scan add 6 to 20 slices of the same patient; "
     "the AI then gives one answer for all of them. Press **Save** so that a doctor can check it.", "Open New scan", "scan", "scan"),
    (r"(add|create|new|remove|block|register)\b.{0,25}\b(staff|user|account|doctor|nurse|technician|receptionist|employee|colleague)", "**Add staff:** an administrator opens *Settings*, tab **Staff**, and creates the account with a role. The demo hospital has no accounts: switch the role in the sidebar.",
     "Open Settings", "settings", "admin"),
    (r"password", "**Passwords:** an administrator sets a new one under *Settings*, tab **Staff**. After five wrong tries an account is locked for five minutes.", "Open Settings", "settings", "admin"),
    (r"\bback ?up\b", "**Backup:** an administrator downloads a copy of all records under *Settings*, tab **Backup**.", "Open Settings", "settings", "admin"),
    (r"\b(api )?key\b|\b(gemini|groq|ollama|chat ?gpt|claude|ai engine|free mode)\b", "**Who writes the medical answers:** press **Who writes the answers** at the top of this page. Free mode quotes our checked text. Groq and Gemini give free keys; Ollama runs on your own computer.",
     None, None, None),
    (r"(change|switch|other|different)\b.{0,20}\brole|log ?(out|in)|sign ?(out|in)\b", "**Role and sign-out** are at the bottom of the sidebar. In the demo hospital you can switch between doctor, technician, reception and administrator.", None, None, None),
]
GUIDE = [(rx(p), *rest) for p, *rest in GUIDE]

# ------------------------------------------------ questions about the day's work
COUNT = rx(r"\bhow (many|much)\b|\bnumber of\b|\bcount\b|\btotal\b|\bany\b|\blist\b|\bshow\b|\bwhich\b|\bwho\b|\bwhat\b|\bare there\b|\bis there\b|\bdo (we|i) have\b|\bdoes\b|\bopen\b|\bgive\b|\bsee\b|\btell\b|\btoday'?s\b")
FIRST = rx(r"\b(who|which (one|patient|scan|case)|what)\b.{0,40}\b(first|most urgent|urgent(ly)?|priority|next)\b.{0,25}$|most urgent|\bpriorit|urgent (case|patient|scan)s?")
WORK = rx(r"\bpatients?\b|\bscans?\b|\bcases?\b|\breports?\b|\bresults?\b|\bwork ?list\b|\breview list\b|\bqueue\b")
WAIT = rx(r"\bwaiting\b|\bpending\b|\bunsigned\b|\bnot (yet )?(signed|checked|reviewed)|\b(have|has)n'?t (yet )?been (signed|checked|reviewed|approved)|\b(over)?due\b.{0,12}\breview|\bto (be )?(sign|check|review)(ed)?\b|\breview list\b|\bqueue\b|\bwork ?list\b|\bneeds? (a |my )?(doctor|review|signature|signing|checking)|\bleft to\b|\bbacklog\b")
SUSPECT = rx(r"\bsuspicious\b|\bflagged\b|\bcancer (cases|patients|scans)\b|\b(patients?|scans?|cases?) (with|for|show(ing)?|look(ing)?( like)?) (a )?(possible |suspected )?(cancer|tumou?rs?)\b|\bpositive\b")
VISIT = rx(r"\bappointments?\b|\bvisits?\b|\bschedule\b|\bbooked\b|\bbookings?\b|\bcoming (in )?(today|tomorrow|this week)|\bcalendar\b")
TODAY, TOMORROW, WEEK = rx(r"\btoday('?s)?\b|\bright now\b|\bthis (morning|afternoon|evening)\b"), rx(r"\btomorrow('?s)?\b"), rx(r"\bthis week('?s)?\b|\bnext (few|7|seven) days\b|\bnext week\b|\bweekly\b")
OURS = rx(r"\bwe\b|\bour\b|\bthis hospital\b|\bthe hospital\b|\bregistered\b|\bin the (system|records?|database|list)\b|\btoday\b|\bthis week\b|\bso far\b|\bwaiting\b|\bsigned\b|\bare there\b|\bdo i have\b|\btotal\b")
DAY = rx(r"\b(summar(y|i[sz]e)|overview|status|report|brief(ing)?|update)\b.{0,20}\b(today|the day|hospital|my day|shift)\b|\b(today'?s|daily|morning) (summary|overview|status|brief(ing)?|update|work|tasks?)\b|what (should|do) i (have to )?do (today|now|next)|what'?s (up|new|on|happening) today|how is (the|my|our) (day|hospital)")
GOOD = rx(r"\bhow (accurate|good|reliable|exact|correct)\b.{0,40}\b(ai|model|app|system|you|test|scan|computer|software|it|this|reading|mri|ct|detection)\b|\b(accuracy|sensitivity|specificity|(error|success|failure) rate|auc|false (positive|negative)s?|false alarms?)\b|how often is (the ai|it|the app|the model) (right|wrong)")

NOT_HERE = rx(r"\bx-? ?rays?\b|\bpet\b|\becgs?\b|\bekg\b|\bblood (tests?|reports?|results?)\b|\blab (tests?|reports?|results?)\b|\bmammogra\w+|\bbone density\b|\burine tests?\b|\bendoscop\w+")
NOT_KEPT = rx(r"\bdischarg\w+|\bicu\b|\bventilator|\bvital signs?\b|\bbeds? (are )?(free|available)\b|\b(free|empty|available) beds?\b|\binventory\b|\bsuppl(y|ies)\b|\bcode blue\b|\bon duty\b|\bshifts?\b|\bsalar(y|ies)\b|\bcanteen\b|\bambulance\b|\b(current|taking|prescribed) (any )?(prescribed )?(medicines?|medications?|meds)\b")
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()

# ------------------------------------------------ questions about the scan that the chat is about
SCAN = [  # (what is asked, pattern); the first that fits is used
    ("cancer", rx(r"\b(is|does|do|could|can|might) (it|this|that|he|she|they|the (patient|scan|image|result|picture))\b.{0,20}\b(cancer(ous)?|malignant|benign|serious|dangerous|positive|normal)\b( or not)?$|\bhave (a )?(cancer|tumou?r)\b.{0,10}$|cancer or not|\bcancer status\b|\b(the|this) (scan|image)\b.{0,30}\bsuspicious\b|\bconfirm\w*\b.{0,15}\bcancer\b|\byes ?(/|or) ?no\b")),
    ("map", rx(r"\bheat ?map\b|\b(red|blue|yellow|orange|colou?red|bright|highlighted|marked)\b.{0,15}\b(area|spot|part|region|colou?r|place|zone)|\bcolou?rs?\b.{0,20}\b(mean|show)|second (picture|image)|grad-?cam|where (is|does|did|are).{0,30}\b(tumou?r|cancer|lump|look|looking|see|problem|it)\b")),
    ("sure", rx(r"\b(how|why) (sure|certain|confident|unsure|not sure|uncertain)\b|\bwhy .{0,25}\b(not sure|unsure|uncertain)\b|\bconfiden(ce|t)\b|\bprobabilit|\bpercent(age)?\b|\bhow (accurate|reliable)\b|\bhow likely is (it|this)\b(?! to )|\bcan (i|we) trust\b|\bcould (it|this|the ai) be wrong\b|\bis (it|this|the ai) (right|correct|sure|reliable)\b")),
    ("doctor", rx(r"^(?!.*second opinion).*\b(doctor|dr\.?|doc)\b.{0,25}\b(say|said|think|thought|decid|agree|sign|write|wrote|diagnos|conclu)|\b(has|is|was) (it|this|the scan|the report).{0,15}\bsigned\b|\bwho signed\b|\bdecision\b|\b(final|confirmed) (diagnosis|result)|\bdoctor'?s (decision|opinion|note|diagnosis|view)")),
    ("earlier", rx(r"\b(earlier|prior|previous|older|past|last|first) (scan|image|result|test|report|picture)s?\b|\bother (scans|images|reports|pictures)\b|\bscan history\b|\bhistory of (the )?scans\b|\bnew(er)? scan results?\b|\bchang(e|es|ed)\b.{0,45}\b(since|last|previous|before|compared)\b|\bcompare\b.{0,20}\b(scan|before|last|previous)|\b(grown|changed|bigger|smaller|better|worse)\b.{0,15}\b(since|(than|from) (before|last|earlier|the last|previous|yesterday))\b")),
    ("summary", rx(r"\bsummar(y|i[sz]e)\b|\boverview\b|\b(tell me|what do (we|you) know) about (this|the|him|her|them)\b|\bwho is (this|the patient)\b|\b(patient|case) (details|history|information|info)\b|\b(age|allerg(y|ies|ic)|blood group|history|symptoms) (of|does|for) (this|the|he|she) ?(patient|have)?|\ballergic\b|\ballerg(y|ies)\b(?!.*\b(caus|food|season))|how old is")),
    ("result", rx(r"\bwhat (did|does|has|do) (the )?(ai|scan|image|app|model|computer|picture|report|it|you)\b.{0,15}\b(find|found|see|show|say|think|detect|tell|result)\b|\b(the|this|ai|scan|my|his|her|patient'?s) (result|finding|reading|answer|outcome)s?\b|^(result|finding|diagnosis)s?$|^what'?s the (diagnosis|verdict|outcome|result|finding)s?\b|\b(any|is there an?|shows?) .{0,12}\babnormal(ity|ities)?\b|\banything (wrong|unusual|strange|bad)\b|\bwhat is (the|this) (result|finding|diagnosis|scan)\b|^explain (this|the|it)( scan| result| report| image)?( to me)?$")),
]
THEY = rx(r"\b(he|she|his|her|him|hers|this (patient|person)|the (patient|person)|that (patient|person))\b")
MEDICAL = rx(r"\bsymptoms? of\b|\btreat|\bchemo|\bradio(therapy|active)|\bradiation|\bsurg(ery|ical)|\bcur(e|ed|able)\b|\bcauses?\b|\bcaused\b|\b(eat|drink|diet|food|smok\w+|tobacco|gutka|alcohol)\b|\binherit|\bgenes?\b|\bgenetic|"
             r"\bhurts?\b|\bpain(ful)?\b|\bcontagious|\bbiops|\bsurviv|\bspread|\bcost|\bprevent|\bmeans?\b")
SAFE = rx(r"[a-z]+|[\u0900-\u0D7F]+")
COMMON = {"the", "and", "you", "can", "how", "who", "what", "this", "that", "for", "with", "has", "have", "his", "her", "she", "him", "are", "was", "not", "any", "all", "new", "old", "day", "may", "will", "does", "did",
          "open", "show", "find", "give", "tell", "about", "doctor", "patient", "scan", "report", "result", "hope", "rose", "grace", "joy", "sunny", "will", "may"}
ASKS_PERSON = rx(r"\b(show|open|find|search|who|about|status|when|where|phone|number|report|results?|scans?|appointment|visit|patient|mr|mrs|ms|summar\w*|details?|record|history|file|contact|allerg\w*|symptoms?|called|named|signed|diagnos\w*)\b|'s\b")


def people_named(q, d):
    """Registered patients that a question names: by number (OV-00012, SC-00014), full name, or one unusual part of the name."""
    code = re.search(r"\b(OV|SC)[- ]?0*(\d+)\b", q, re.I) or re.search(r"\b(patient|scan)(?: (?:no\.?|number|id|code))? #?0*(\d{1,6})\b", q, re.I)
    if code:
        row = d.patient(int(code[2])) if code[1].upper() in ("OV", "PATIENT") else d.one("SELECT p.* FROM patients p JOIN scans s ON s.patient_id=p.id WHERE s.id=?", int(code[2]))
        return [row] if row else []
    words = set(SAFE.findall(q.lower().replace("'s", " "))); full, part = [], []
    for p in d.patients():
        name = [w for w in SAFE.findall(p["name"].lower()) if len(w) > 1]
        if not name:
            continue
        if set(name) <= words and (len(name) > 1 or name[0] not in COMMON):
            full.append(p)
        elif any(w in words and len(w) > 2 and w not in COMMON for w in name):
            part.append(p)
    return full or (part if ASKS_PERSON.search(q) or len(words) <= 3 else [])


def without_names(q, d):
    """The question as it may be sent to an AI service: registered names, patient numbers and phone numbers taken out."""
    names = {re.escape(w) for p in d.patients() for w in SAFE.findall(p["name"].lower()) if len(w) > 2 and w not in COMMON}
    if names:
        one = "|".join(sorted(names, key=len, reverse=True)); q = re.sub(rf"\b(?:{one})(?:\s+(?:{one}))*\b", "the patient", q, flags=re.I)
    q = re.sub(r"\b(?:OV|SC)[- ]?\d+\b", "the patient", q, flags=re.I)
    q = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[e-mail]", q)
    return re.sub(r"(?<![\d.])\+?\d(?:[\s-]?\d){7,}", "[number]", q)


def few(n, one, many=None):
    return f"{n} {one if n == 1 else many or one + 's'}"


HOWTO = {"patient": "register a patient", "scan": "upload a scan", "sign": "sign the report", "report": "download the report", "visit": "book an appointment"}


PLAIN = {  # how each wish is asked for plainly
    "waiting": "How many scans are waiting?", "first": "Who should I see first?", "visits": "Who is coming today?", "totals": "How many patients do we have?", "suspicious": "Which scans are suspicious?", "day": "What is happening today?",
    "howto_patient": "How do I register a patient?", "howto_scan": "How do I read a new scan?", "howto_sign": "How do I sign a report?", "howto_report": "How do I get the PDF report?", "howto_visit": "How do I book an appointment?",
    "quality": "How accurate is the AI?", "s_result": "What did the AI find?", "s_sure": "How sure is the AI?", "s_map": "What do the colours mean?", "s_cancer": "Is this cancer?", "s_summary": "Summarise this patient",
    "s_doctor": "What did the doctor decide?", "s_earlier": "Are there earlier scans?"}
RIGHT = {"waiting": "results", "first": "results", "suspicious": "results", "visits": "visits", "howto_scan": "scan", "howto_sign": "results", "howto_report": "reports", "howto_visit": "visits", "quality": "quality"}


class Desk:
    def __init__(self, d, role, may, esc, when, said, now, person, card, intents=None):
        """d: records; may: the role's rights; intents: see intents.py; the rest are helpers of state.py and parts.py, so that this file needs no Streamlit."""
        self.intents = intents; self.d, self.role, self.may, self.esc, self.when, self.said, self.now, self.person, self.card = d, role, may, esc, when, said, now, person, card

    def answer(self, question, scan=None, before=None) -> Reply | None:
        """scan: the one the chat is about; before: number of the patient that the last answers were about."""
        q = in_english(" ".join(question.replace("’", "'").split())); bare = re.sub(r"[?!.,;:]+$", "", q).strip()
        if rag.DISTRESS.search(q) or rag.URGENT.search(q):
            return None
        for test, reply in ((HELLO, self.hello), (THANKS, lambda: Reply("You're welcome. Ask me anything else, any time.")), (FINE, lambda: Reply("Good. Is there anything else you want to know?")),
                            (BYE, lambda: Reply("Goodbye, and take care.")), (WHO, self.who), (ABLE, self.able)):
            if test.search(bare):
                return reply()
        named = people_named(q, self.d)
        if named and not (HOW.search(q) and self.guide(q)):
            return self.people(named, q)
        if before and not scan and THEY.search(q) and (ASKS_PERSON.search(q) or re.search(r"\b(waiting|next|old|age|blood|from|live)\b", q, re.I)) and not MEDICAL.search(q) and not rag.OUTLOOK.search(q) and not (HOW.search(q) and self.guide(q)) and self.d.patient(before):
            return self.people([self.d.patient(before)], q)
        if re.search(r"\b(OV|SC)[- ]?\d+\b|\b(patient|scan)( (no\.?|number|id|code))? #?\d{1,6}\b", q, re.I):
            return Reply("There is no patient or scan with this number.", [("Open Patients", "patients", {})])
        if scan and self.may("results"):
            kind = next((k for k, p in SCAN if p.search(bare)), None)
            if kind:
                return self.about_scan(scan, kind)
        return (HOW.search(q) and self.guide(q)) or self.work(q, scan) or self.guess(q, scan)

    def guess(self, q, scan=None):
        """Other wordings, recognised by their likeness to examples. None = a medical question, or too unclear."""
        want = self.intents.of(q, bool(scan)) if self.intents else None
        if not want or MEDICAL.search(q) and not want.startswith("s_"):
            maybe = [] if MEDICAL.search(q) or topic_of(q) or not self.intents else [PLAIN[w] for w in self.intents.maybe(q) if (scan or not w.startswith("s_")) and (self.may(RIGHT[w]) if w in RIGHT else True)]
            return Reply("I'm not sure what you mean. Is it one of these?", ask=maybe) if maybe else None
        if want.startswith("s_"):
            if scan and self.may("results"):
                return self.about_scan(scan, want[2:])
            return Reply("Which patient do you mean? Type the name, the patient number (OV-00001) or the scan number (SC-00001)." if self.may("results") else "Your role can't see medical results. Please ask a doctor or a technician.")
        if want == "other" or want in ("waiting", "first", "suspicious", "totals") and NOT_HERE.search(q):
            return self.not_here()
        if want.startswith("howto_"):
            return self.guide(HOWTO[want[6:]])
        topic = topic_of(q)
        return {"waiting": lambda: self.waiting(q, topic), "first": lambda: self.waiting(q, topic, first=True), "visits": lambda: self.visits(q), "suspicious": lambda: self.suspicious(topic),
                "totals": lambda: self.totals(q if re.search(r"\bpatients\b", q, re.I) or not re.search(r"\b(people|persons?|patient|registered|admitted|admissions?)\b", q, re.I) else q + " patients", topic),
                "quality": lambda: self.quality(q, scan), "day": self.day}[want]()

    # -------------------------------------------- small talk
    def hello(self):
        hour = self.now().hour
        return Reply(f"Good {'morning' if hour < 12 else 'afternoon' if hour < 17 else 'evening'}. I can look things up in the hospital's records and answer questions about the eight tests. What do you need?")

    def who(self):
        return Reply("I'm the OncoVision assistant, a computer program and not a doctor. I look things up in this hospital's records, explain how to use the system, and answer questions about "
                     "cancer from medical sources that you can open and check.")

    def able(self):
        out = ["- **Medical questions:** causes, symptoms, next steps, outlook, side effects, which doctor to see", "- **How to use the system:** \"How do I register a patient?\""]
        if self.may("results"):
            out.insert(0, "- **The day's work:** \"Who should I see first?\", \"How many scans are waiting?\"")
            out.insert(1, "- **A patient:** type the name or number, for example OV-00001")
        else:
            out.insert(0, "- **Appointments and patients:** \"Who is coming today?\", or type a patient's name")
        return Reply("You can ask me about:\n" + "\n".join(out))

    def guide(self, q):
        for pattern, text, words, page, right in GUIDE:
            if pattern.search(q):
                ok = not right or self.may(right)
                return Reply(text + ("" if ok else f" Your role ({self.role.lower()}) can't do this."), [(words, page, {"patients": {"patient": None}, "review": {"case": None}}.get(page, {}))] if ok and page else [])

    # -------------------------------------------- patients
    def people(self, rows, q=""):
        if len(rows) > 1:
            shown = rows[:5]
            return Reply(f"{len(rows)} patients fit. Which one do you mean?\n" + "\n".join(f"- {self.esc(p['name'])}, {patient_code(p['id'])}, {self.person(p)}" for p in shown),
                         [(self.esc(p["name"]), "patients", {"patient": p["id"]}) for p in shown])
        p = self.d.patient(rows[0]["id"]); visits = [v for v in self.d.visits(p["id"])]; links = [("Open patient", "patients", {"patient": p["id"]})]
        text = f"**{self.esc(p['name'])}** ({patient_code(p['id'])}), {self.person(p)}"
        if p["phone"]:
            text += f", phone {self.esc(p['phone'])}"
        text += f". Doctor in charge: {self.esc(p['doctor']) or 'not set'}."
        if self.may("results"):
            facts = [f"{n}: {self.esc(p[k])}" for n, k in (("Symptoms", "symptoms"), ("History", "history"), ("Allergies", "allergies")) if p[k] and p[k] != "None"]
            text += "\n\n" + ". ".join(facts) + "." if facts else ""; scans = self.d.scans(patient_id=p["id"])
            for s in scans[:5]:
                text += "\n- " + self.scan_line(s)
            if not scans:
                text += "\n\nNo scans yet."
            else:
                s = scans[0]; links = [("Open the scan", "review", {"case": s["id"]}), *links]
                if self.may("assistant"):
                    links.append(("Ask about this scan", "assistant", {"about": s["id"]}))
        text += self.next_visits(visits)
        return Reply(text, links, p["id"])

    def next_visits(self, visits):
        ahead = [v for v in visits if v["status"] in ("Booked", "Arrived") and v["at"] >= self.start(0)]
        return "\n\n" + (f"Next appointment: {self.said(ahead[0]['at'])}, {ahead[0]['department']} ({ahead[0]['status'].lower()})." if ahead else "No appointment is booked.")

    def reading(self, s):
        return f"not sure, leaning {s['pred']}" if s["unsure"] else s["pred"]

    def scan_line(self, s, name=False):
        who = f"**{self.esc(s['patient'])}**, " if name else ""
        state = f"signed by {self.esc(s['signed_by'])}: {self.esc(s['diagnosis'])}" if s["status"] == SIGNED else "waiting for a doctor"
        return f"{who}{test_name(s['module'])} {scan_code(s['id'])}, {self.said(s['created'])}. AI: {self.reading(s)}{' (suspicious)' if s['flagged'] else ''}; {state}."

    # -------------------------------------------- the scan on screen
    def about_scan(self, s, kind):
        r = s["result"]; p = self.d.patient(s["patient_id"]); reviews = self.d.reviews(s["id"]); last = reviews[0] if reviews else None; open_it = [("Open the scan", "review", {"case": s["id"]})]
        cancers = " or ".join(r["positive"]); risk = f"{r['risk']:.1%}"; signed = f"{self.esc(last['doctor'])} signed it {self.said(last['created'])}: **{self.esc(last['diagnosis'])}** ({last['decision'].lower()})." if last else \
            "No doctor has signed it yet, so this is only a draft."
        ai = f"The AI is **not sure**; it leans to **{r['pred']}** ({r['confidence']:.1%})" if r["unsure"] else f"The AI's answer is **{r['pred']}** with {r['confidence']:.1%} confidence"
        flag = f"The cancer probability is {risk}, {'above' if s['flagged'] else 'below'} the warning level of {r['limit']:.0%}, so the scan is {'marked **suspicious**' if s['flagged'] else 'not flagged'}."
        if kind == "cancer":
            if last:
                text = f"The doctor's decision counts: {signed} The AI said {self.reading(s)}, cancer probability {risk}."
            else:
                text = (f"Nobody can say that from the AI alone. It looks **suspicious**: the cancer probability is {risk}." if s["flagged"] else
                        f"The AI does not flag it: the cancer probability is {risk}. That does not rule cancer out.") + " Only a doctor can decide, usually after a biopsy. " + signed
        elif kind == "map":
            text = ("The coloured picture shows **where the AI looked**. Red and yellow spots influenced its answer most, blue ones hardly. " +
                    ("In CT scans with an outlined area, that outline is where the AI sees a tumour. " if r["module"] in ("lung", "kidney") else "") +
                    "It is a hint, not an exact border of a tumour: if the bright spot lies outside the organ, don't trust the answer.")
        elif kind == "sure":
            text = f"{ai}{' because ' + r['why'] if r['unsure'] and r.get('why') else ''}. The confidence is calibrated: of all answers given with 80% confidence, about 80% are right on test images. {flag}" + \
                   (f" {r['proof']}" if r.get("proof") else "") + " A doctor must check it."
        elif kind == "doctor":
            text = signed + (f" Notes: {self.esc(last['notes'])}" if last and last["notes"] else "") + (f" There are {len(reviews) - 1} earlier decisions in the history." if len(reviews) > 2 else " There is one earlier decision in the history." if len(reviews) == 2 else "")
        elif kind == "earlier":
            others = [x for x in self.d.scans(patient_id=p["id"]) if x["id"] != s["id"]]
            text = ("Other scans of this patient:\n" + "\n".join("- " + self.scan_line(x) for x in others[:5]) + "\n\nThe AI reads each scan on its own. It doesn't measure growth; a radiologist has to compare the pictures." if others else
                    "This is the only scan of this patient in the system, so there is nothing to compare it with.")
            open_it = [(f"Open {scan_code(x['id'])}", "review", {"case": x["id"]}) for x in others[:3]] or open_it
        elif kind == "summary":
            facts = [f"- **{n}:** {self.esc(v)}" for n, v in (("Reason for the scan", s["comment"]), ("History", p["history"]), ("Allergies", p["allergies"]), ("Blood group", p["blood"])) if v]
            text = f"**{self.esc(p['name'])}** ({patient_code(p['id'])}), {self.person(p)}. {test_name(s['module'])} {scan_code(s['id'])} with {few(r['n_images'], 'image')}, taken {self.said(s['created'])}.\n" + "\n".join(facts) + \
                   f"\n- **AI reading:** {self.reading(s)}, cancer probability {risk}{' (suspicious)' if s['flagged'] else ''}\n- **Doctor:** {signed}" + self.next_visits(self.d.visits(p["id"]))
        else:
            others = ", ".join(f"{c} {v:.1%}" for c, v in sorted(zip(r["classes"], r["probs"]), key=lambda x: -x[1]) if c != r["pred"])
            text = f"{ai}. {flag} The other answers: {others}. {signed}"
            if last and last["decision"].startswith("Disagree"):
                text = f"The doctor disagreed with the AI. {signed} The AI had said {self.reading(s)}."
        if kind in ("result", "cancer") and s["flagged"] and not last:
            text += f" ({'This counts' if len(r['positive']) == 1 else 'These count'} as cancer here: {cancers}.)" if cancers != r["pred"] else ""
        return Reply(text, open_it)

    # -------------------------------------------- the day's work
    def start(self, days):
        """Midnight of a day in the hospital's time zone, written like the times in the records."""
        from hospital.store import iso
        return iso(self.now().replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=days))

    def span(self, q):
        """(words, first moment, end) of the days that a question about appointments means."""
        q = q.lower(); now = self.now()
        m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)? (?:of )?(%s)[a-z]*\b|\b(%s)[a-z]* (\d{1,2})(?:st|nd|rd|th)?\b" % ("|".join(MONTHS), "|".join(MONTHS)), q)
        if m:
            day, month = int(m[1] or m[4]), MONTHS.index(m[2] or m[3]) + 1
            for year in (now.year, now.year + 1):  # the next time this date comes
                try:
                    n = (now.replace(year=year, month=month, day=day) - now).days
                except ValueError:
                    break
                if n > -60:
                    return f"on {day} {MONTHS[month - 1].title()}", self.start(n), self.start(n + 1)
        if re.search(r"\bday after tomorrow\b", q):
            return "the day after tomorrow", self.start(2), self.start(3)
        if re.search(r"\btomm?orr?ow?\b|\btomm?oro\b|\btmrw\b|\btmw\b", q):
            return "tomorrow", self.start(1), self.start(2)
        if re.search(r"\byesterday\b", q):
            return "yesterday", self.start(-1), self.start(0)
        for i, d in enumerate(DAYS):
            if re.search(rf"\b{d}s?\b", q):
                n = (i - now.weekday()) % 7
                return f"on {d.title()}", self.start(n), self.start(n + 1)
        if WEEK.search(q) or re.search(r"\b(upcoming|coming up|next appointments?|all|month)\b", q):
            n = 31 if "month" in q else 7
            return f"in the next {n} days", self.start(0), self.start(n)
        return "today", self.start(0), self.start(1)

    def past(self, q):
        """(words, first moment, end) of the days that a question about scans or patients means; all time when it names none."""
        q = q.lower(); end = self.start(1)
        m = re.search(r"\b(?:last|past|previous) (\d{1,3}) ?(hours?|hrs?|days?|weeks?|months?)\b", q)
        if m:
            n, unit = int(m[1]), m[2][0]
            n = max(1, round(n / 24)) if unit == "h" else n * {"d": 1, "w": 7, "m": 30}[unit]
            return f" in the last {n} days" if n > 1 else " since yesterday", self.start(1 - n if n > 1 else -1), end
        for words, pattern, a, b in ((" yesterday", r"\byesterday\b", -1, 0), (" today", TODAY.pattern, 0, 1), (" in the last 7 days", r"\b(this|last|past) week\b|\bweekly\b", -6, 1), (" in the last 30 days", r"\b(this|last|past) month\b|\bmonthly\b", -29, 1)):
            if re.search(pattern, q):
                return words, self.start(a), self.start(b)
        return "", "", "9"

    def work(self, q, scan=None):
        if NOT_KEPT.search(q) and not MEDICAL.search(q) and not topic_of(q):
            return self.not_here()
        if DAY.search(q):
            return self.day()
        if GOOD.search(q):
            return self.quality(q, scan)
        if VISIT.search(q) and (COUNT.search(q) or TODAY.search(q) or TOMORROW.search(q) or WEEK.search(q) or len(q.split()) <= 3) and not HOW.search(q):
            return self.visits(q)
        topic = topic_of(q); rows = WORK.search(q) or WAIT.search(q)
        if NOT_HERE.search(q) and re.search(r"\bhow many\b|\b(pending|waiting|suspicious|list of|unsigned)\b", q, re.I):
            return self.not_here()
        if FIRST.search(q) and not HOW.search(q) and (WORK.search(q) or re.search(r"\b(see|seen|check|sign|review|treat|call|start|attend\w*)\b", q, re.I)) and not re.search(r"\b(doctor|specialist|test|treatment|symptom)s?\b", q, re.I):
            return self.waiting(q, topic, first=True)
        if rows and WAIT.search(q) and (COUNT.search(q) or len(q.split()) <= 4):
            return self.waiting(q, topic)
        if WORK.search(q) and SUSPECT.search(q) and COUNT.search(q) and not MEDICAL.search(q) and not rag.OUTLOOK.search(q) and not re.search(r"\b(after|mean|if|should|why|does|do)\b", q, re.I):
            return self.suspicious(topic)
        if re.search(r"\b(signed|finished|completed)\b", q, re.I) and WORK.search(q) and COUNT.search(q):
            return self.signed(q)
        if re.search(r"\b(how many|number of|total|count|list|show)\b", q, re.I) and re.search(r"\b(patients|scans|cases|reports|mris?|cts?|ultrasounds?|photos|slides)\b", q, re.I) and (OURS.search(q) or len(q.split()) <= 6):
            return self.totals(q, topic)
        return None

    def not_here(self):
        return Reply(f"This system doesn't keep that. It has patients, appointments and reports for eight tests: {', '.join(test_name(t) for t in TESTS)}.")

    def no(self):
        return Reply("Your role can't see medical results. Please ask a doctor or a technician.")

    def waiting(self, q, topic=None, first=False):
        if not self.may("results"):
            return self.no()
        rows = [s for s in self.d.scans(WAITING) if not topic or s["module"] in topic]; what = f" ({' or '.join(test_name(t) for t in topic)})" if topic else ""
        if not rows:
            return Reply(f"No scan is waiting{what}. Every one has been checked.", [("Open Review list", "review", {"case": None})])
        sus = sum(s["flagged"] for s in rows); head = f"**{few(len(rows), 'scan')}** {'is' if len(rows) == 1 else 'are'} waiting for a doctor{what}; {sus} suspicious."
        if first:
            s = rows[0]
            return Reply(f"Start with {self.scan_line(s, True)[:-1]}. The list puts suspicious scans first, then those where the AI is not sure, then the oldest. {head}",
                         [(f"Open {scan_code(s['id'])}", "review", {"case": s["id"]}), ("Open Review list", "review", {"case": None})], s["patient_id"])
        return Reply(head + "\n" + "\n".join("- " + self.scan_line(s, True).replace("; waiting for a doctor", "") for s in rows[:6]) + (f"\n- and {len(rows) - 6} more" if len(rows) > 6 else ""),
                     [("Open Review list", "review", {"case": None}), (f"Open the first: {scan_code(rows[0]['id'])}", "review", {"case": rows[0]["id"]})])

    def suspicious(self, topic=None):
        if not self.may("results"):
            return self.no()
        rows = [s for s in self.d.scans() if s["flagged"] and (not topic or s["module"] in topic)]; wait = [s for s in rows if s["status"] == WAITING]
        return Reply(f"The AI marked **{few(len(rows), 'scan')}** as suspicious, and {len(wait)} of them still {'waits' if len(wait) == 1 else 'wait'} for a doctor." +
                     ("\n" + "\n".join("- " + self.scan_line(s, True) for s in (wait + [s for s in rows if s not in wait])[:6]) if rows else ""), [("Open Review list", "review", {"case": None})])

    def signed(self, q):
        if not self.may("results"):
            return self.no()
        words, a, b = self.past(q); rows = [s for s in self.d.scans(SIGNED) if a <= s["signed_at"] < b]
        return Reply(f"**{few(len(rows), 'scan')}** {'was' if len(rows) == 1 else 'were'} signed{words}." + ("\n" + "\n".join("- " + self.scan_line(s, True) for s in rows[:5]) if rows else ""), [("Open Reports", "reports", {})] if self.may("reports") else [])

    def totals(self, q, topic=None):
        if re.search(r"\bpatients\b", q, re.I) and not topic and not re.search(r"\bscans?\b|\bscanned\b", q, re.I):
            rows = self.d.patients(); words, a, b = self.past(q)
            if words not in ("", " today", " in the last 7 days"):
                n = sum(a <= (p["created"] or "") < b for p in rows)
                return Reply(f"**{few(n, 'patient')}** {'was' if n == 1 else 'were'} registered{words}, and {len(rows)} in total.", [("Open Patients", "patients", {"patient": None})])
            new = [p for p in rows if p["created"] and p["created"] >= self.start(-6)]; today = [p for p in rows if p["created"] and p["created"] >= self.start(0)]
            return Reply(f"**{few(len(rows), 'patient')}** {'is' if len(rows) == 1 else 'are'} registered: {len(today)} new today, {len(new)} in the last 7 days.", [("Open Patients", "patients", {"patient": None})])
        if not self.may("results"):
            return self.no()
        words, a, b = self.past(q); rows = [s for s in self.d.scans() if (not topic or s["module"] in topic) and a <= s["created"] < b]
        kinds = {t: sum(s["module"] == t for s in rows) for t in TESTS}; wait = sum(s["status"] == WAITING for s in rows)
        return Reply(f"**{few(len(rows), 'scan')}**{words}{' of this kind' if topic else ''}: {wait} waiting for a doctor, {len(rows) - wait} signed." +
                     ("\n" + "\n".join(f"- {test_name(t)}: {n}" for t, n in kinds.items() if n) if rows else ""), [("Open Reports", "reports", {})] if self.may("reports") else [])

    def visits(self, q):
        if not self.may("visits"):
            return Reply("Your role can't open the appointments. Please ask reception.")
        words, a, b = self.span(q); rows = [v for v in self.d.visits() if a <= v["at"] < b and v["status"] != "Cancelled"]
        if not rows:
            return Reply(f"No appointments {words}.", [("Open Appointments", "visits", {})])
        return Reply(f"**{few(len(rows), 'appointment')}** {words}:\n" + "\n".join(f"- {self.when(v['at'])}: **{self.esc(v['patient'])}**, {v['department']}, {self.esc(v['reason'])} ({v['status'].lower()})" for v in rows[:10]) +
                     (f"\n- and {len(rows) - 10} more" if len(rows) > 10 else ""), [("Open Appointments", "visits", {})])

    def day(self):
        out, links = [], []
        if self.may("results"):
            rows = self.d.scans(WAITING); new = [s for s in self.d.scans() if s["created"] >= self.start(0)]
            out.append(f"- **{few(len(rows), 'scan')}** waiting for a doctor, {sum(s['flagged'] for s in rows)} of them suspicious"); out.append(f"- {few(len(new), 'scan')} taken today")
            if rows:
                out.append(f"- First in line: {self.scan_line(rows[0], True)}"); links.append((f"Open {scan_code(rows[0]['id'])}", "review", {"case": rows[0]["id"]}))
        if self.may("visits"):
            v = [v for v in self.d.visits() if self.start(0) <= v["at"] < self.start(1) and v["status"] != "Cancelled"]
            out.append(f"- {few(len(v), 'appointment')} today" + (": " + ", ".join(f"{self.when(x['at']).split(', ')[1]} {self.esc(x['patient'])}" for x in v[:6]) if v else "")); links.append(("Open Appointments", "visits", {}))
        return Reply("Today at a glance:\n" + "\n".join(out), links)

    def quality(self, q, scan=None):
        keys = [scan["module"]] if scan and not topic_of(q) else topic_of(q) or []
        if not keys:
            keys = list(TESTS)
        lines = []
        for k in keys:
            m = self.card(k); lines.append(f"- **{test_name(k)}:** {m['test_accuracy']:.0%} right, finds {m['test_cancer_sensitivity']:.0%} of the cancers, clears {m['test_cancer_specificity']:.0%} of the scans without cancer")
        return Reply("On test images that the AI never saw in training:\n" + "\n".join(lines) + "\n\nAt a new hospital it is usually less accurate. That is why a doctor checks every scan.",
                     [("Open Model quality", "quality", {})] if self.may("quality") else [])


# ------------------------------------------------ which test is a question about?
TOPICS = [
    (("lung_histo",), r"\b(lung|pulmonary)\b.{0,25}\b(slide|tissue|biopsy slide|histo\w*|patholog\w*)\b|\b(slide|tissue) .{0,15}\blung\b"),
    (("brain",), r"\bbrain\b|\bglioma|\bglioblastoma|\bmeningioma|\bpituitary\b|\bmri\b|\bskull\b|\bhead (scan|tumou?r)|\bneuro"),
    (("lung",), r"\blungs?\b|\bchest\b|\bpulmon|\bcough"),
    (("kidney",), r"\bkidneys?\b|\bstones?\b|\brenal\b|\burine\b|\burolog|\bnephro"),
    (("breast",), r"\bbreasts?\b|\bmammogra|\bfibroadenoma|\bnipple"),
    (("skin",), r"\bskin\b|\bmoles?\b|\bmelanoma|\bbasal cell|\bsunscreen|\bdermat|\bsunburn"),
    (("oral",), r"\bmouth\b|\boral\b|\btongue\b|\bgums?\b|\bgutka\b|\bpaan\b|\bkhaini\b|\bsupari\b|\bareca\b|\bbetel\b|\bleukoplakia|\blips?\b|\bcheek\b"),
    (("colon_histo",), r"\bcolon\b|\bcolorectal\b|\bbowels?\b|\brectal\b|\brectum\b|\bcolonoscop|\bpolyps?\b|\bstools?\b"),
]
TOPICS = [(keys, rx(p)) for keys, p in TOPICS]


def topic_of(q):
    """The tests a question names, as a tuple of module keys, or None."""
    return next((keys for keys, p in TOPICS if p.search(q)), None)
