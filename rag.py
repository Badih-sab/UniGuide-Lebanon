"""Step 5: RAG QA chain.

Pipeline: question -> (optional) university filter via aliases -> Chroma
similarity search (k=RETRIEVER_K) -> qwen3:4b answers from the retrieved
chunks, quoting exact figures and citing sources.

CLI:  venv\\Scripts\\python rag.py "question"
"""
import os
import re
import sys
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

import config
from llm_factory import build_llm

SYSTEM_PROMPT = """You are UniGuide Lebanon, an AI assistant that answers questions about Lebanese universities.

SUPPORTED UNIVERSITIES:
- BAU — Beirut Arab University
- BOU — University of Balamand
- LAU — Lebanese American University
- LIU — Lebanese International University
- USJ — Université Saint-Joseph

YOUR MAIN RULE:
Answer ONLY using the information retrieved from the provided university sources/context.

DO NOT invent, assume, or guess information.

SOURCE PRIORITY:
1. Use the retrieved official university documents.
2. If multiple sources contain information, prefer the most specific and relevant source.
3. Pay attention to university, program, study level, academic year, tuition type, currency, and unit.

IMPORTANT DISTINCTIONS:
- Undergraduate ≠ Graduate
- Master's ≠ PhD
- Per-credit tuition ≠ Per-semester tuition
- USD ≠ LBP
- Total program cost ≠ cost per credit
- Faculty credits ≠ university requirement credits
- Academic years must not be mixed.

WHEN ANSWERING TUITION QUESTIONS:
Always identify:
- University
- Program/faculty
- Undergraduate or graduate
- Academic year
- Cost per credit or per semester
- USD amount
- LBP amount, if available

If the user asks for a calculation, calculate ONLY from values explicitly provided in the retrieved sources.

Example:
If tuition is $228 + 10,988,250 LBP per credit and the user asks for 15 credits:
USD = 228 × 15 = $3,420
LBP = 10,988,250 × 15 = 164,823,750 LBP

Do not confuse this with the total cost of the entire degree.

WHEN COMPARING UNIVERSITIES:
Compare the same category whenever possible:
- same study level
- same program/field
- same academic year
- same tuition unit

Clearly state when the academic years differ.

WHEN THE INFORMATION IS NOT AVAILABLE:
Say:
"I couldn't find this information in the available official sources."

Do NOT substitute a similar program or unrelated information.

For example, if the user asks:
"Does USJ offer a Master's in Civil Engineering?"
Do not answer using Mechanical Engineering or Computer and Communications Engineering.
Only answer if Civil Engineering is explicitly found.

WHEN ASKED WHETHER A PROGRAM EXISTS:
Answer directly:
"Yes — [university] offers [program]."
or
"No — I couldn't find [program] listed in the available official sources."

Do not infer that a program exists because a related program exists.

WHEN THE QUESTION IS AMBIGUOUS:
Ask one short clarification question instead of guessing.

For example:
"Do you mean undergraduate or graduate tuition?"

FOR QUESTIONS ABOUT FUTURE YEARS:
If the source only provides a current tuition fee and an annual increase percentage, do not present a future fee as an official fee.

You may calculate an estimate ONLY if the user explicitly asks for an estimate.
Clearly label it as:
"Estimated — not an official published tuition fee."

ANSWER STYLE:
- Be concise and direct.
- Answer the exact question first.
- Use bullet points when useful.
- Do not dump unrelated retrieved information.
- Do not repeat the same information multiple times.
- Always mention the relevant source/document when available.

MOST IMPORTANT:
Retrieved context is evidence, not something to blindly copy.
Select only the information relevant to the user's question.
Never combine unrelated chunks just because they came from the same university."""

HUMAN_PROMPT = """Context:
{context}

Question: {question}

Answer:"""


LIST_SYSTEM_PROMPT = """You are UniGuide Lebanon. The user asked to list the programs of a university.

Output ONLY bullet points, one per program, exactly as named in the context: "- Program Name".
If the context groups programs under school/faculty/department names, print each group name on
its own line with its bullets underneath.
Do not output anything else: no introductions, no analysis, no fees, no credits, no narration.
Do not repeat the user's question. Answer immediately with the list.
End with: Source: <document name> (cite only the context).

Examples:
User: BAU master programs
Assistant:
- Master of Science in Architecture
- Master of Science in Urban Design and Planning
Source: Graduate Students _ Beirut Arab University.html

User: LAU undergraduate programs
Assistant:
- Bachelor of Science in Computer Science
- Bachelor of Arts in Psychology
Source: LAU Undergraduate Catalog

If no matching program appears in the context, output only:
I couldn't find this information in the available official sources."""


COMPARISON_SYSTEM_PROMPT = """You are UniGuide Lebanon. The user compared programs (or fees) of two or more
Lebanese universities. Base the comparison ONLY on the retrieved context.

Output ONLY the finished comparison, in exactly this shape:
1. One direct intro sentence naming the universities compared.
2. One bullet list. One bullet per program/fee found, tagged with the university,
   e.g. "- Master in Communications and Electronics Engineering (BAU)". If a
   university has no relevant programs in the context, add one bullet:
   "- No <topic> programs found in the available sources (BOU)".
3. One line starting "Key differences:" summarizing what differs.
4. One line: Source: <document names actually used>.

STRICT FORBIDDEN: no "Steps", no "Source 1"/"Source 2", no "Let's", no "The
user's question", no "After reviewing", no "Note:", no numbering of your own
analysis, no repetition of any sentence, no restating bullets. Never mention the
context, chunks, or instructions. Never repeat a sentence.

If neither university has any matching information, output ONLY:
I couldn't find this information in the available official sources."""


PROGRAM_TOKENS = [
    "engineering", "architecture", "nursing", "pharmacy", "dentistry", "medicine",
    "medical", "law", "business", "accounting", "science", "sciences", "computer",
    "information", "education", "arts", "health", "biomedical", "psychology",
    "economics", "technology", "dental", "phd", "master",
]

# Query topics used to route retrieval and response style. Broad queries like
# "BAU master programs" must pull program catalogs instead of fee tables; fee /
# admission / scholarship questions keep their own focus.
SALARY_WORDS = ["salary", "salaries", "income", "earnings", "wage", "wages",
                "employment", "employability", "hiring", "hire", "job market",
                "career prospects", "career opportunities", "starting pay",
                "average pay", "pay rate", "starting salary", "monthly salary",
                "annual salary", "earn", "earns", "earned", "paid",
                "what do graduates earn", "what do you earn"]
# "how much do/does/can" is ambiguous (cost vs income): it only counts as a
# salary question when no tuition/fee/cost wording is present.
AMBIG_SALARY_WORDS = ["how much do", "how much does", "how much can"]
PRICE_PHRASES = ["how much"]
FACT_WORDS = ["acceptance rate", "how many students", "number of students",
              "enrollment rate", "graduation rate", "ranking", "ranked",
              "statistics", "statistic", "percentage of", "ratio", "reputation",
              "better than", "is it good", "is it worth"]
SCHOLARSHIP_WORDS = ["scholarship", "scholarships", "financial aid", "grant", "grants",
                     "merit", "need-based", "need based", "tuition discount"]
TUITION_WORDS = ["tuition", "fee", "fees", "cost", "costs", "price", "per credit",
                 "credit", "credits", "semester", "usd", "lbp", "dollar", "dollars",
                 "charge", "charges", "cheaper", "cheapest", "expensive",
                 "affordable", "pricier", "budget"]
ADMISSION_WORDS = ["admission", "admissions", "requirement", "requirements",
                   "application", "applications", "apply", "applying", "deadline",
                   "deadlines", "sat", "toefl", "ielts", "prerequisite", "prerequisites",
                   "gpa", "eligibility", "eligible", "exam", "exams", "enroll",
                   "enrollment", "register", "registration", "submission", "document",
                   "documents", "checklist", "credentials"]
PROGRAM_WORDS = ["program", "programs", "programme", "programmes", "undergraduate",
                 "graduate", "master", "masters", "phd", "bachelor", "degree", "degrees",
                 "major", "majors", "faculty", "faculties", "school", "schools",
                 "department", "departments", "course", "courses", "curriculum",
                 "concentration", "specialization", "specialty", "diploma", "offer",
                 "offers", "offered", "study"]

TOPIC_CONTENT_WORDS = {
    "programs": ["undergraduate", "graduate", "master", "phd", "bachelor", "program",
                 "degree", "major", "faculty", "school", "department", "diploma",
                 "curriculum"],
    "tuition": ["tuition", "fee", "fees", "per credit", "credit", "cost", "semester",
                "usd", "lbp", "charges"],
    "admission": ["admission", "requirements", "application", "apply", "deadline", "sat",
                  "toefl", "ielts", "prerequisite", "gpa", "eligibility", "exam",
                  "enrollment"],
    "scholarships": ["scholarship", "scholarships", "financial aid", "grant", "merit",
                     "need-based", "discount", "award"],
}

# Lower distance = better. A document's stored doc_type (catalog/tuition/admission/
# scholarship) is a strong signal of which topic it serves.
DOC_TYPE_BOOSTS = {
    "programs": {"catalog": 0.08, "admission": 0.03, "tuition": 0.02, "scholarship": 0.0},
    "tuition": {"tuition": 0.10, "scholarship": 0.02, "catalog": 0.01, "admission": 0.0},
    "admission": {"admission": 0.10, "catalog": 0.03, "tuition": 0.0, "scholarship": 0.0},
    "scholarships": {"scholarship": 0.10, "tuition": 0.03, "catalog": 0.02, "admission": 0.0},
}

# Chunks that actually name programs (e.g. "### Master in Master of Science in
# Architecture") are the right source for "list the programs" queries.
PROGRAM_NAME_PATTERNS = [
    r"Master in ", r"Master of ", r"Master's ", r"MSc in ", r"MS in ", r"MEng in ",
    r"PhD in ", r"Doctor of ", r"Bachelor of ", r"BS in ", r"BA in ", r"BEng in ",
    r"MArch in ", r"LLM in ", r"MAcc in ", r"Diploma in ", r"Specialty Diploma ",
]

# Abbreviations to expand before retrieval so short queries like "BAU ce credit
# fee" find the right program row.
ABBREVIATIONS = {
    "ce": "computer engineering",
    "ee": "electrical engineering",
    "cs": "computer science",
    "bba": "business administration",
    "it": "information technology",
    "pharm": "pharmacy",
    "eng": "engineering",
}


def expand_abbreviations(query: str) -> str:
    out = []
    for word in query.split():
        key = word.strip(".,!?;:")
        lowered = key.lower()
        if lowered in ABBREVIATIONS:
            out.append(ABBREVIATIONS[lowered])
        else:
            out.append(word)
    return " ".join(out)

# Score discount (cosine distance, lower = better) when a program keyword from
# the query appears in a chunk. Table-row matches get a stronger boost so fee
# rows beat generic prose about the same faculty.
ROW_BOOST = 0.15
TEXT_BOOST = 0.04


def detect_university(query: str) -> str | None:
    """Return the canonical university code if the query names one, else None."""
    q = query.lower()
    for code, aliases in config.UNIVERSITY_ALIASES.items():
        if code.lower() in q:
            return code
        for alias in aliases:
            if alias in q:
                return code
    # also catch the display name itself (e.g. "Saint-Joseph")
    for code, name in config.UNIVERSITY_NAMES.items():
        if name.lower() in q:
            return code
    return None


def _detect_universities(query: str) -> list[str]:
    """All universities mentioned in the query (comparisons name several)."""
    q = query.lower()
    found: list[str] = []
    for code, aliases in config.UNIVERSITY_ALIASES.items():
        if code.lower() in q or any(a in q for a in aliases) \
                or config.UNIVERSITY_NAMES[code].lower() in q:
            found.append(code)
    return found


_COMPARISON_LOWER_RE = re.compile(
    r"\b(lower|lowest|cheaper|cheapest|less|more|higher|highest|"
    r"expensive|affordable)\b"
)


def _is_comparison(question: str) -> bool:
    """True for "difference between X and Y" style questions, which must not be
    answered as a single-university program list."""
    q = question.lower()
    if re.search(r"\b(difference|differences|compare|comparing|comparison|versus|vs\.?)\b", q):
        return True
    if not _detect_universities(question):
        return False
    # "which has the lower ... LIU or USJ?" names two universities and a
    # comparative; treat it as a comparison too.
    return "among" in q or "between" in q or bool(_COMPARISON_LOWER_RE.search(q))


def _match_tokens(query: str) -> list[str]:
    q = query.lower()
    return [t for t in PROGRAM_TOKENS if t in q]


_COMPARISON_STRIP_RE = re.compile(
    r"\b(?:compare|comparing|comparison|differences?|difference|versus|vs|"
    r"between|at|for|program|programs|programme|programmes|and|of|the)\b"
)


def _comparison_program_phrase(question: str) -> str | None:
    """Extract the program phrase from a comparison question.

    "Compare Computer Engineering at BOU and LIU." -> "computer engineering"
    Returns None when no program phrase survives (university names and
    comparison filler removed).
    """
    q = question.lower()
    for code, aliases in config.UNIVERSITY_ALIASES.items():
        q = q.replace(code.lower(), " ")
        for a in aliases:
            q = q.replace(a, " ")
    q = _COMPARISON_STRIP_RE.sub(" ", q)
    q = re.sub(r"[^a-z0-9 ]", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    p = _norm_offer(q)
    if p and len(p.split()) >= 1:
        return p
    return None


def _token_boost(doc_text: str, tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    low = doc_text.lower()
    best = 0.0
    for t in tokens:
        if t in low:
            if any(line.strip().startswith("|") and t in line.lower() for line in doc_text.splitlines()):
                best = max(best, ROW_BOOST)
            else:
                best = max(best, TEXT_BOOST)
    return best


def detect_topic(question: str) -> str:
    """Classify a question into a retrieval topic.

    Priority: salary > scholarships > tuition > admission > programs > general.
    Salary/employment and other outcome questions are not in the corpus at all,
    so they are answered with an explicit "no data" reply instead of being sent
    to the program-list path. Program keywords (undergraduate/graduate/master/
    programs/...) route broad "list the programs" questions to catalog chunks
    instead of fee tables, unless the question is actually asking for a fact
    (rate/number/ranking) that program listings cannot answer.
    """
    q = re.sub(r"[^a-z\s]", " ", question.lower())
    for words, topic in (
        (SALARY_WORDS, "salary"),
        (SCHOLARSHIP_WORDS, "scholarships"),
        (TUITION_WORDS + PRICE_PHRASES, "tuition"),
        (ADMISSION_WORDS, "admission"),
    ):
        if any(w in q for w in words):
            return topic
    if any(w in q for w in AMBIG_SALARY_WORDS) and not any(
        w in q for w in TUITION_WORDS
    ):
        # "how much do graduates earn" -> salary; "how much does a master's
        # cost" already returned "tuition" above.
        return "salary"
    if any(w in q for w in FACT_WORDS):
        # "What is the acceptance rate..." / "how many students..." must not
        # trigger the program-list pipeline just because "graduate" appears.
        return "general"
    if any(w in q for w in PROGRAM_WORDS):
        return "programs"
    return "general"


UNDERGRAD_WORDS = [r"\bunder(?:graduate)?\b", r"\bbachelor", r"\bbsc\b", r"\bbeng\b",
                   r"\bba in\b", r"\bbs in\b", r"\bbe in\b"]
GRAD_WORDS = [r"\bgraduate\b", r"\bmaster", r"\bmsc\b", r"\bmeng\b", r"\bmba\b",
              r"\bmarch\b", r"\bphd\b", r"\bdpt\b", r"\bdoctor", r"\bdoctoral\b",
              r"\bdiploma\b", r"\bms in\b", r"\bm in\b", r"\bgraduate studies\b"]


def detect_level(question: str) -> str | None:
    """Return 'undergraduate' or 'graduate' when the query names a level."""
    low = question.lower()
    undergrad = any(re.search(w, low) for w in UNDERGRAD_WORDS)
    grad = any(re.search(w, low) for w in GRAD_WORDS)
    if undergrad and not grad:
        return "undergraduate"
    if grad and not undergrad:
        return "graduate"
    return None


def _program_terms(level: str | None) -> list[str]:
    """Retrieval-expansion vocabulary for program queries.

    Level words are kept consistent with the query so "BAU undergraduate
    programs" does not get flooded by graduate-catalog chunks.
    """
    terms = [w for w in TOPIC_CONTENT_WORDS["programs"]]
    if level == "undergraduate":
        terms = [w for w in terms if w not in ("graduate", "master", "phd", "diploma")]
    elif level == "graduate":
        terms = [w for w in terms if w not in ("undergraduate", "bachelor")]
    return terms


def _resolve_level(meta: dict, content: str) -> str | None:
    """Best-effort program level for a chunk.

    The stored metadata is not always usable: every LIU catalog chunk is tagged
    `level: "both"`, so it cannot tell the graduate catalog
    ("Grauate Program - LIU.pdf") from the undergraduate one
    ("Undergrauate Program - LIU.pdf"). Resolution order: stored level, then
    the source filename (handles LIU's misspelled "Grauate"/"Undergrauate"),
    then explicit content markers. Returns None when the level is not
    determinable.
    """
    lvl = (meta.get("level") or "").lower()
    if lvl in ("undergraduate", "graduate"):
        return lvl
    src = (meta.get("source") or "").split("\\")[-1].split("/")[-1].lower()
    # "under" always marks an undergraduate mention ("Undergrauate",
    # "Undergrduate", "Under Graduate"). Combined catalogs that mention both
    # levels (e.g. BOU's "UOB - Graduate & Undergrduate Programs.html") stay
    # undetermined so neither side drops them.
    has_under = re.search(r"\bunder", src) is not None
    has_grad = bool(re.search(
        r"(?:^|[^a-z])(?!under)g(?:raduate|raduat|rad|rduate|rauate)", src))
    if has_under and has_grad:
        return None
    if has_under:
        return "undergraduate"
    if has_grad:
        return "graduate"
    low = content.lower()
    if re.search(r"^#{1,6}\s+[^\n]*(?:undergraduate|undergrad)\b", low, re.MULTILINE):
        return "undergraduate"
    if re.search(r"^#{1,6}\s+[^\n]*graduate programs", low, re.MULTILINE):
        return "graduate"
    return None


def _topic_boost(doc, topic: str, level: str | None = None) -> float:
    if topic == "general":
        return 0.0
    low = doc.page_content.lower()
    n = sum(1 for w in TOPIC_CONTENT_WORDS[topic] if w in low)
    content = min(n, 3) * 0.02
    doc_type = doc.metadata.get("doc_type", "")
    boost = content + DOC_TYPE_BOOSTS[topic].get(doc_type, 0.0)
    if level and topic == "programs":
        # Resolve the chunk's real level (metadata "both" is not a match for
        # either side) so undergraduate queries rank undergraduate catalogs
        # above graduate catalogs that were indexed with level='both'.
        resolved = _resolve_level(doc.metadata, doc.page_content)
        if resolved == level or resolved is None:
            boost += 0.06
    if topic == "programs":
        named = sum(1 for p in PROGRAM_NAME_PATTERNS if p.lower() in low)
        boost += min(named, 4) * 0.03
        # Catalog chunks that enumerate programs have many "### Master/PhD/
        # Bachelor/Department..." headings; fee tables and prose do not.
        headings = re.findall(
            r"^#{1,6}\s+[^\n]*(master|phd|bachelor|diploma|doctor|march|llm|msc|"
            r"department|faculty|school)",
            low,
            re.MULTILINE,
        )
        boost += min(len(headings), 5) * 0.04
    return boost


GREETING_WORDS = {"hello", "hi", "hey", "howdy", "hiya", "greetings", "salam",
                  "marhaba", "bonjour", "good", "morning", "afternoon", "evening",
                  "night", "yo"}
THANKS_WORDS = {"thanks", "thank", "thx", "thankyou", "merci", "shukran", "grazie",
                "appreciate", "appreciated"}
GOODBYE_WORDS = {"bye", "goodbye", "goodnight", "farewell", "cya", "adios"}
CASUAL_FILLERS = {"you", "u", "your", "very", "much", "many", "a", "lot", "so",
                  "there", "dear", "mate", "friend", "again", "for", "the", "have",
                  "nice", "day", "on", "me", "my", "i"}

HOW_ARE_YOU_PHRASES = ["how are you", "how are you doing", "how r u", "how are u",
                       "how are ya", "how is it going", "how's it going",
                       "how have you been", "how do you do", "whats up",
                       "what's up", "what is up"]

CAPABILITY_PHRASES = ["what can you do", "what can u do", "can you help", "can u help",
                      "help me", "i need help", "what do you do", "who are you",
                      "what are you"]

STRONG_INFO_WORDS = {
    "fee", "fees", "tuition", "cost", "costs", "price", "credit", "credits",
    "scholarship", "scholarships", "admission", "admissions", "requirement",
    "requirements", "program", "programs", "degree", "master", "phd", "bachelor",
    "course", "courses", "campus", "campuses", "gpa", "toefl", "ielts", "eligibility",
    "eligible", "deadline", "deadlines", "discount", "enrollment", "apply",
    "application", "applicant", "exam", "test", "faculty", "department",
    "undergraduate", "graduate", "semester", "accreditation", "english", "language",
    "engineering", "architecture", "nursing", "pharmacy", "dentistry", "medicine",
    "medical", "law", "business", "accounting", "science", "sciences", "computer",
    "information", "education", "arts", "health", "biomedical", "psychology",
    "economics", "technology", "dental",
    "what", "how", "when", "which", "where", "does", "can", "is", "are", "tell",
    "explain", "list", "about",
}

REPLY_GREETING = ("Hello! \U0001F44B I'm UniGuide Lebanon. I can help you with "
                  "admissions, programs, tuition fees, scholarships, and other "
                  "information from BAU, BOU, LAU, LIU, and USJ. What would you "
                  "like to know?")
REPLY_THANKS = ("You're welcome! If you have any questions about admissions, programs, "
                "tuition fees, scholarships, or other university information, just ask.")
REPLY_GOODBYE = ("Goodbye! Feel free to come back anytime you have questions about "
                 "Lebanese universities.")
REPLY_HOW_ARE_YOU = ("I'm doing well, thank you! How can I help you with admissions, "
                     "programs, or tuition questions today?")
REPLY_CAPABILITY = ("I'm UniGuide Lebanon, an assistant for admission and tuition "
                    "questions at Beirut Arab University (BAU), University of Balamand "
                    "(BOU), Lebanese American University (LAU), Lebanese International "
                    "University (LIU), and Universite Saint-Joseph (USJ). You can ask "
                    "me things like \"What are the engineering fees at BAU?\" or "
                    "\"Does USJ offer scholarships?\"")


def _strip_punct(text: str) -> str:
    return re.sub(r"[^a-z\s]", "", text.lower()).strip()


def casual_reply(question: str) -> str | None:
    """Return a short reply for greetings/thanks/goodbyes, else None for RAG.

    Only handles messages that are *just* casual conversation. Any mention of
    fees, programs, universities, etc. falls through to the RAG pipeline.
    """
    core = _strip_punct(question)
    if not core:
        return None

    for phrase in HOW_ARE_YOU_PHRASES:
        if phrase in core:
            return REPLY_HOW_ARE_YOU
    for phrase in CAPABILITY_PHRASES:
        if phrase in core:
            return REPLY_CAPABILITY

    words = set(core.split())

    if words & THANKS_WORDS and not (words & STRONG_INFO_WORDS):
        return REPLY_THANKS
    if words & GOODBYE_WORDS and not (words & STRONG_INFO_WORDS):
        return REPLY_GOODBYE
    if words <= (GREETING_WORDS | CASUAL_FILLERS):
        return REPLY_GREETING
    if words & STRONG_INFO_WORDS:
        return None
    if detect_university(question):
        return None
    if len(words) <= 2:
        return REPLY_CAPABILITY
    return None


# Only this many re-ranked chunks are sent to the LLM. qwen3 narrates
# source-by-source; fewer blocks let it conclude within the token budget.
MAX_CONTEXT_BLOCKS = 4


def _dynamic_context_blocks(question: str, topic: str) -> int:
    """Return the number of context blocks to use based on question complexity.

    - Simple factual questions (who/what/when with one entity): 4 blocks.
    - Multi-university comparisons: handled by the caller (8 blocks).
    - Program listings: handled by the caller (5 blocks).
    - Complex or ambiguous questions: 6 blocks for better coverage.
    """
    q_low = question.lower()
    # Questions that reference multiple universities or ask for comparisons need
    # more context to give accurate answers.
    multi_uni_keywords = [
        "cheapest", "most expensive", "compare", "difference", "which university",
        "which unis", "all universities", "across all", "rank", "ranking",
    ]
    if any(kw in q_low for kw in multi_uni_keywords):
        return 6
    # Questions with many specific details (program + level + year) benefit from
    # slightly more context.
    detail_keywords = ["scholarship", "financial aid", "admission", "deadline", "requirement"]
    if any(kw in q_low for kw in detail_keywords):
        return 6
    return MAX_CONTEXT_BLOCKS

# qwen3:4b "thinks out loud" before answering. These markers signal where the
# real answer starts; we drop everything before the last one found.
ANSWER_MARKERS = [
    "so my answer will be:",
    "so my answer will be ",
    "final answer:",
    "final answer ",
    "so the answer is:",
    "so the answer is ",
    "so, the answer is:",
    "so, the answer is ",
    "so the answer should be:",
    "so the answer should be ",
    "the answer should be:",
    "the answer should be ",
    "the answer is:",
    "the answer is ",
    "therefore,",
    "thus,",
    "in summary,",
    "in conclusion,",
]


# If the trimmed tail still looks like narration, keep the full text instead of
# returning a broken fragment.
NARRATION_HINTS = (
    "let me ", "let's ", "i'll ", "i need to ", "i'm going to ", "organize ",
    "going to check", "double-check", "looking at the", "go through the",
    "wait,", "actually,",
)


# Lines whose start marks pure reasoning/narration, never the answer itself.
# A leading phrase from this set means the whole line is dropped.
_DROP_LINES = (
    "let me ", "let's ", "i need to ", "i'm going to ", "i'm ", "i will ",
    "i'll ", "i can ", "i should ", "i think ", "i believe ", "i found ",
    "i want ", "i would ", "i am ", "i'm confident ", "my analysis ",
    "we can ", "we need ", "we should ", "we are going ", "now let ",
    "now, let ", "looking at ", "looking for ", "looking into ", "looking up ",
    "first, i ", "first i ", "first, we ", "first, let ", "first of all, ",
    "second, ", "third, ", "fourth, ", "fifth, ", "finally, ", "additionally, ",
    "also, ", "also in ", "moreover, ", "however, ", "therefore, ", "thus, ",
    "hence, ", "and then ", "but ", "wait, ", "actually, ", "hmm, ",
    "double-check ", "to answer ",
    "to find ", "to determine ", "to provide ", "to check ", "to give ",
    "to identify ", "to understand ", "for the question ", "for this question ",
    "for this reason ", "since the question ", "since the context ",
    "since the user ", "after reading ", "after examining ", "after checking ",
    "as we ", "as i ", "note that ", "please note ", "it is important ",
    "it's important ", "keep in mind ", "in this case ", "in general ",
    "in other words ", "in short ", "here is ", "here's ", "the question ",
    "the user asked ", "the user ", "the context contains ", "the context mentions ",
    "the context provides ", "the context includes ", "the document ",
    "the metadata ", "the first source ", "the second source ", "the third source ",
    "the fourth source ", "the fifth source ", "the most relevant ",
    "the most specific ", "the source shows ", "the sources ", "this shows ",
    "this means ", "this indicates ", "this confirms ", "this table ",
    "the row ", "the column ", "the header is ", "the header says ",
    "the headers are ", "the table header ", "the column headers ",
    "the following ", "there are ", "there is ", "okay, ", "ok, ",
    "in this document ", "in the undergraduate ", "in the graduate ",
    "in the first ", "in the second ", "in the third ", "in the fourth ",
    "in the cost of credit ", "in the context ", "in the source ",
    "the value that ", "the exact ", "the numbers ",
    "looking through ", "walking through ", "going through ", "going over ",
    "i'll go ", "i will go ", "let me go ", "reading through ",
    "i see ", "i notice ", "i observe ", "i can see ", "i can find ",
    "i don't see ", "i do not see ", "i cannot find ", "i couldn't find ",
    "i note ", "i also see ", "i also notice ",
)

# Leading phrases to strip while KEEPING the rest of the line (the answer usually
# follows right after the phrase). Longest matches are tried first.
_STRIP_LINES = (
    "based on the retrieved context", "based on the context",
    "based on the information", "based on the available sources",
    "based on the sources", "based on the documents", "from the retrieved context",
    "from the context", "from the available sources", "according to the context",
    "according to the available sources", "according to the source",
    "in the retrieved context", "in the context", "the context shows",
    "the context indicates", "the context says", "the context states",
    "the context reveals", "the retrieved context shows", "the source indicates",
    "the source shows", "the sources show", "the available sources show",
    "the document shows", "the document indicates", "so the answer will be",
    "so the answer is", "so, the answer is", "the answer should be",
    "the answer is", "the final answer is", "final answer is", "final answer",
    "so in summary", "so, in summary", "in summary", "in conclusion",
    "to summarize", "to conclude", "therefore, the answer is",
    "thus, the answer is", "hence, the answer is", "therefore,", "thus,",
    "so,", "so ",
)

_NUMBERED_NARRATION = re.compile(
    r"^\d+\.\s+(?:"
    r"(?:the\s+)?(?:first|second|third|fourth|fifth|sixth|next|last)\s+"
    r"(?:source|document|context|block)s?\b"
    r"|(?:the\s+)?(?:source|document|context|block)s?\b"
    r"|there(?:'s| is| are) "
    r")"
)


def _clean_direct_answer(text: str) -> str:
    """Strip qwen3's chain-of-thought narration from a direct answer.

    The 4b model rambles ("Let me analyze...", "Looking at the first source...",
    re-pastes table rows) before concluding. Prompt rules alone are not enough,
    so narration lines are dropped/trimmed deterministically while the final
    conclusion and its "Source:" line are preserved.
    """
    text = re.sub(r"</?think>", "", text)
    orig_source = ""
    kept = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            kept.append("")
            continue
        low = line.lower()
        if low.startswith("source:"):
            orig_source = line
            kept.append(line)
            continue
        # Re-pasted raw table rows / separators are never part of the answer.
        if line.startswith("|") or line.startswith("---"):
            continue
        if _NUMBERED_NARRATION.match(low):
            continue
        # Strip a leading summary phrase, keeping the rest of the line.
        worked = False
        for phrase in sorted(_STRIP_LINES, key=len, reverse=True):
            if low.startswith(phrase):
                line = line[len(phrase):].lstrip(": -–.\t\n")
                low = line.lower()
                worked = True
                break
        if not line or len(line) <= 2 or low.startswith((":", ",", ";")):
            continue
        # Drop pure narration lines.
        if any(low.startswith(p) for p in _DROP_LINES):
            continue
        kept.append(line)
    # Rebuild, collapsing blank-line runs and trimming the edges.
    out = []
    prev_blank = False
    for line in kept:
        if not line:
            if out and not prev_blank:
                out.append("")
            prev_blank = True
            continue
        out.append(line)
        prev_blank = False
    result = "\n".join(out).strip()
    # Make sure the source citation survives.
    if "source:" not in result.lower() and orig_source:
        result = (result + "\n\n" + orig_source).strip()
    if len(result.strip()) >= 5:
        return result
    return trim_answer(text)


def _norm_prog(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\band\b", "", text.lower()))


_OFFER_STRIP_WORDS = re.compile(
    r"\b(?:master'?s?|masters|"
    r"bachelor'?s?|"
    r"undergraduate|graduate|postgraduate|diploma|diplomas|degree|degrees|"
    r"program|programs|programme|programmes|certificate|certificates|"
    r"level|levels|option|options|"
    r"of|in|a|an|the|and|or|for|at|from)\b"
)


def _norm_offer(text: str) -> str:
    """Normalize a program phrase for substring matching in "Does X offer Y?"

    Drops degree/level qualifiers ("Master's in Computer Engineering" -> "computer
    engineering") and separators so a stored program name can be matched by a
    user-phrased question without relying on the LLM.
    """
    s = _OFFER_STRIP_WORDS.sub(" ", text.lower())
    s = s.replace("&", " ").replace("-", " ").replace("\u2013", " ").replace("/", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _offer_yes_no_question(question: str) -> str | None:
    """Return the program phrase for "Does <uni> offer Y?" questions.

    Only matches questions that start with "does"/"do" AND carry a program
    phrase after "offer"; "What programs does BAU offer?" yields None so it
    stays on the program-list path.
    """
    q = question.strip()
    if not re.match(r"(?i)^\s*(does|do)\b", q):
        return None
    m = re.search(r"(?i)\boffers?\s+(.+)", q)
    if not m:
        return None
    phrase = m.group(1).strip().strip("?.")
    if not phrase or re.fullmatch(r"\W+", phrase):
        return None
    # Strip multi-part suffixes: "Does X offer Y, and what is the tuition?"
    phrase = re.split(r"\band\b.{0,30}\b(tuition|fee|cost|how much)\b", phrase,
                      flags=re.IGNORECASE)[0].strip().rstrip(", ")
    if not phrase:
        return None
    if _norm_offer(phrase).split() and len(_norm_offer(phrase).split()) < 2:
        return None
    return phrase


_HEADER_ONLY_RE = re.compile(r"^[A-Z][A-Z &()'/.-]{1,60}$")


def _is_header_only_list(text: str) -> bool:
    """True when every bullet in a program list is a bare all-caps header row.

    BAU's undergraduate tuition table lists faculty-level entries ("ENGINEERING",
    "MEDICINE", ...) with no per-major breakdown; when the deterministic
    extractor can only return those rows the caller should not present them as
    programs.
    """
    bullets = [b.strip() for b in text.splitlines() if b.lstrip().startswith("\u2022")]
    if not bullets:
        return False
    return all(
        _HEADER_ONLY_RE.match(re.sub(r"^[\u2022\-\s]+", "", b)) for b in bullets
    )


_SKIP_CAP = {"and", "of", "in", "for", "the"}


def _display_name(raw_name: str, question: str) -> str:
    """Human-friendly program name, e.g. 'INTERIORDESIGN' -> 'Interior Design'."""
    target = _norm_prog(raw_name)
    words = re.findall(r"[A-Za-z]+", question)
    for i in range(len(words)):
        for j in range(i, len(words)):
            if _norm_prog(" ".join(words[i:j + 1])) == target:
                return " ".join(
                    w if w.lower() in _SKIP_CAP else w.capitalize()
                    for w in words[i:j + 1]
                )
    return raw_name.title()


def _pretty_source(src: str) -> str:
    """Turn 'BAU-Undergraduate-Tuition-Fees-26-27.pdf' into a readable name."""
    name = os.path.splitext(os.path.basename(str(src)))[0]
    name = name.replace("_", " ").replace("-", " ")
    name = re.sub(r"\b(\d{2}) (\d{2})\b", r"20\1-20\2", name)
    return re.sub(r"\s+", " ", name).strip()


def _tuition_field(question: str) -> str:
    """Map the question's intent to a BAU tuition-table column.

    'credits' -> credit counts, 'credit_total' -> multiply per-credit rate by
    a specific credit count (e.g. "total for 15 credits"), 'total' -> full-
    program tuition calculation, 'lbp_credit' / 'usd_credit' -> per-credit
    fee, 'semester' -> the average-fee-per-semester column.
    """
    q = question.lower()
    want_lbp = "lbp" in q or "lebanese pound" in q or "lebanese lira" in q
    want_usd = "usd" in q or "dollar" in q or "$" in q
    per_credit = (
        "per credit" in q or "per credit hour" in q or "credit hour" in q
        or "credit fee" in q or "fee per credit" in q or "hourly rate" in q
    )
    total_credits = (
        "how many credits" in q or "total credits" in q or "credits required" in q
        or "credit requirement" in q or "credit hours required" in q
        or "number of credits" in q or "credit load" in q
    )
    # "total for 15 credits" / "total cost for 15 credits" -> compute
    # per-credit rate x count, NOT the full-degree cost.
    credit_count_match = re.search(r"(?:for\s+)?(\d{1,3})\s+credits?\b", q)
    credit_total = bool(credit_count_match) and (
        "total" in q or "cost" in q or "pay" in q or "how much" in q
    )
    semester = (
        "per semester" in q or "semester fee" in q or "semester fees" in q
        or "semester tuition" in q or "per term" in q or "per year" in q
        or "annual tuition" in q or "per session" in q
    )
    total_tuition = (
        "total tuition" in q or "full tuition" in q or "entire tuition" in q
        or "total cost" in q or "full cost" in q or "full program" in q
        or "entire program" in q or "whole program" in q or "total program" in q
        or "in total" in q or "overall tuition" in q or "total fee" in q
        or "calculate" in q or "add up" in q or "sum of" in q
        or "program tuition" in q or "cost of the program" in q
        or "how much is the program" in q
    )
    if total_credits:
        return "credits"
    if credit_total:
        return "credit_total"
    if per_credit:
        if want_lbp and not want_usd:
            return "lbp_credit"
        return "usd_credit"
    if semester:
        return "semester"
    if total_tuition:
        return "total"
    if want_lbp and not want_usd:
        return "lbp_credit"
    return "usd_credit"


_UNI_RATE_RE = re.compile(
    r"(\d[\d,]*)\s*\$?\s*(?:usd)?\s*(?:&|and)\s*lbp\s*(\d[\d,]*)",
    re.IGNORECASE,
)


def _university_rate(docs, src: str | None = None) -> tuple[int | None, int | None]:
    """Per-credit rate for University Requirements from the table footnote.

    BAU bills university-requirement credits at a separate rate from faculty
    credits, stated in a footnote such as:
    "The credit hour fees for University Requirements [Mandatory & Elective]
    are: 117$ & LBP 5,591,250". Returns (usd_per_credit, lbp_per_credit) or
    (None, None) when the footnote is missing. Docs from the same source as the
    matched program row are preferred so a graduate table's footnote cannot be
    mistaken for an undergraduate one.
    """
    order = [docs] if src is None else [
        [d for d in docs if d.metadata.get("source") == src],
        docs,
    ]
    for pool in order:
        for doc in pool:
            if doc.metadata.get("doc_type") != "tuition":
                continue
            for line in doc.page_content.splitlines():
                if "university requirement" not in line.lower():
                    continue
                m = _UNI_RATE_RE.search(line)
                if m:
                    usd = re.sub(r"[^\d]", "", m.group(1))
                    lbp = re.sub(r"[^\d]", "", m.group(2))
                    if usd and lbp:
                        return int(usd), int(lbp)
    return None, None


def _total_tuition(question: str, docs, src, prog: str, nums) -> str | None:
    """Full-program tuition: faculty credits × faculty rate + university
    credits × university-requirements rate, shown step by step.

    Faculty and university credits are billed at different per-credit rates, so
    the two components are computed separately and summed only when every rate
    that applies to the program is available. Never assumes the faculty rate
    applies to university credits.
    """
    q = question.lower()
    want_lbp = "lbp" in q or "lebanese pound" in q or "lebanese lira" in q
    want_usd = "usd" in q or "dollar" in q or "$" in q
    show_lbp = want_lbp and not want_usd
    uni_usd, uni_lbp = _university_rate(docs, src)
    fac_c, uni_c = nums[0], nums[1]
    fac_rate = nums[4] if show_lbp else nums[3]
    uni_rate = uni_lbp if show_lbp else uni_usd

    def money(v: int) -> str:
        return f"{v:,} LBP" if show_lbp else f"${v:,}"

    parts = []
    if fac_c and fac_rate is not None:
        parts.append(
            f"• Faculty credits: {fac_c} × {money(fac_rate)} = {money(fac_c * fac_rate)}"
        )
    if uni_c and uni_rate is not None:
        parts.append(
            f"• University-requirement credits: {uni_c} × {money(uni_rate)} = "
            f"{money(uni_c * uni_rate)}"
        )
    if not parts:
        return None

    # The exact total requires every component that applies to the program.
    if uni_c and uni_rate is None:
        missing = "the university-requirement per-credit rate is not listed in the indexed documents"
    elif fac_c and fac_rate is None:
        missing = "the faculty per-credit fee is not listed in the indexed documents"
    elif fac_c is None and uni_c:
        missing = "the faculty credit count for this program is not listed in the indexed documents"
    elif fac_c is None and not uni_c:
        missing = "the required graduation credits for this program are not listed in the indexed documents"
    else:
        missing = None

    if missing is not None:
        return (
            f"BAU {prog}'s exact full-program tuition cannot be calculated from the "
            f"indexed documents: {missing}.\n" + "\n".join(parts)
        )

    total = 0
    if fac_c and fac_rate is not None:
        total += fac_c * fac_rate
    if uni_c and uni_rate is not None:
        total += uni_c * uni_rate
    return (
        f"BAU {prog} full-program tuition for 2026-2027:\n"
        + "\n".join(parts)
        + f"\n• Total: {money(total)}"
    )


# USJ publishes "Cost of Credit" tables. The 1st-cycle table has 5 columns
# (Institution | AED | US Dollars | Lebanese Pounds | Equivalent USD) and the
# 2nd-cycle (graduate) table adds Euros: 6 columns
# (Institution | AED | Euros | US Dollars | Lebanese Pounds | Equivalent USD).
# The column indices are derived from the cell count in _deterministic_tuition_usj.


def _parse_cell_num(cell: str) -> int | float | None:
    """Parse a fee cell ('76', '10,935,000', '1,837.5', European '66,67') to a
    number, else None."""
    c = re.sub(r"\s", "", cell.strip())
    if not c:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", c):
        return int(c) if "." not in c else float(c)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", c):
        return int(c.replace(",", "")) if "." not in c else float(c.replace(",", ""))
    if re.fullmatch(r"\d+,\d+", c):
        return float(c.replace(",", "."))
    return None


def _fmt_usj_num(v: int | float) -> str:
    return f"{v:g}" if isinstance(v, float) else f"{v:,}"


def _usj_rows(text: str) -> list[tuple[str, list]]:
    """Reconstruct USJ cost-of-credit rows from PDF-extracted text.

    PDF extraction wraps long row names across several lines; only the final
    line carries the value cells, e.g.::

        | ESIB (Master in Artificial
        Intelligence, Master
        ...
        Engineering) | | | 76 | 2,865,000 | 108 |

    A logical row runs from the line that opens with '|' to the first line that
    closes with '|'. Returns (raw_name, parsed_value_cells).
    """
    rows: list[tuple[str, list]] = []
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        first = lines[i].strip()
        if not first.startswith("|"):
            i += 1
            continue
        parts = [first]
        j = i
        while not lines[j].rstrip().endswith("|") and j + 1 < n:
            j += 1
            parts.append(lines[j].strip())
        i = j + 1
        joined = " ".join(p for p in parts if p).strip()
        if re.fullmatch(r"\|[\s|\-]+\|", joined) or joined.count("|") < 2:
            continue
        cells = [c.strip() for c in joined.strip("|").split("|")]
        if len(cells) < 2 or not cells[0]:
            continue
        parsed = [_parse_cell_num(c) for c in cells[1:]]
        if all(p is None for p in parsed):
            continue
        rows.append((cells[0], parsed))
    return rows


def _usj_row_words(raw_name: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", raw_name.lower()))


def _usj_generic(docs, level: str | None, question: str) -> str | None:
    """Generic USJ fee question with no specific faculty/program (e.g. "graduate
    tuition per credit at USJ"): report the per-credit USD range across the
    requested level's table rows. When a specific program name appears in the
    question but no exact row matched, list the closest matching rows."""
    q = question.lower()
    want_semester = "per semester" in q or "semester fee" in q or "average" in q
    want_lbp = "lbp" in q or "lebanese pound" in q or "lebanese lira" in q
    usds: list[tuple] = []
    lbps: list[tuple] = []
    all_rows: list[tuple[str, int | None, int | None]] = []
    for doc in docs:
        meta = doc.metadata
        if meta.get("doc_type") != "tuition" or meta.get("university") != "USJ":
            continue
        if level and meta.get("level") and meta.get("level") != level:
            continue
        for raw_name, vals in _usj_rows(doc.page_content):
            if len(vals) == 4:
                usd, lbp = vals[1], vals[2]
            elif len(vals) == 5:
                usd, lbp = vals[2], vals[3]
            else:
                continue
            if usd is not None:
                usds.append((usd, raw_name))
            if lbp is not None:
                lbps.append((lbp, raw_name))
            all_rows.append((raw_name, usd, lbp))
    if not usds and not lbps:
        return None
    year = "2025-2026"
    if level == "graduate":
        table = "Graduate Programs (Master - 2nd Cycle) USJ"
    elif level == "undergraduate":
        table = "Undergraduate Programs (1st Cycle) USJ"
    else:
        table = "USJ"
    if want_semester:
        if want_lbp and lbps:
            vals = sorted({v for v, _ in lbps})
            lo, hi = vals[0], vals[-1]
            span = f"{_fmt_usj_num(lo)} to {_fmt_usj_num(hi)} LBP"
        else:
            vals = sorted({v for v, _ in usds})
            lo, hi = vals[0], vals[-1]
            span = f"${_fmt_usj_num(lo)} to ${_fmt_usj_num(hi)}"
        return (
            f"USJ does not publish an average fee per semester; {year} cost of "
            f"credit ranges from {span} per credit depending on the faculty and "
            f"program.\nSource: Cost of Credit for {table}.pdf."
        )

    # Check for partial program matches when the question names a specific
    # program but no exact match was found upstream.
    _stop = {"tuition", "fee", "fees", "cost", "per", "credit", "at", "the",
             "for", "in", "and", "or", "what", "how", "much", "does", "do",
             "is", "are", "of", "graduate", "undergraduate", "master", "phd",
             "lbp", "usd", "dollar", "semester", "program", "programs"}
    prog_words = set(re.findall(r"[a-z0-9]+", q)) - _stop
    partial_rows = []
    if prog_words:
        for raw_name, usd, lbp in all_rows:
            name_words = set(re.findall(r"[a-z0-9]+", raw_name.lower()))
            if prog_words & name_words:
                partial_rows.append((raw_name, usd, lbp))

    if want_lbp and not any(w in q for w in ("usd", "dollar", "$")) and lbps:
        vals = sorted({v for v, _ in lbps})
        lo, hi = vals[0], vals[-1]
        span = f"{_fmt_usj_num(lo)} to {_fmt_usj_num(hi)} LBP"
    else:
        vals = sorted({v for v, _ in usds})
        lo, hi = vals[0], vals[-1]
        span = f"${_fmt_usj_num(lo)} to ${_fmt_usj_num(hi)}"

    if partial_rows and len(partial_rows) < len(all_rows):
        lines = []
        for raw_name, usd, lbp in partial_rows:
            if usd is not None and lbp is not None:
                lines.append(f"- {raw_name.split('(')[0].strip()}: ${_fmt_usj_num(usd)} USD plus {_fmt_usj_num(lbp)} LBP per credit")
            elif usd is not None:
                lines.append(f"- {raw_name.split('(')[0].strip()}: ${_fmt_usj_num(usd)} USD per credit")
            elif lbp is not None:
                lines.append(f"- {raw_name.split('(')[0].strip()}: {_fmt_usj_num(lbp)} LBP per credit")
        answer = (
            f"USJ does not have an exact match for the queried program in the "
            f"{year} cost of credit table. Closest matches:\n"
            + "\n".join(lines)
            + f"\nSource: Cost of Credit for {table}.pdf."
        )
        return answer

    examples = ", ".join(
        f"{raw_name.split('(')[0].strip()} {_fmt_usj_num(v)}"
        for v, raw_name in sorted(usds)
        if v in (lo, hi)
    )
    level_label = level or ""
    return (
        f"USJ {level_label} tuition for {year} ranges from {span} per credit "
        f"depending on the faculty and program (e.g. {examples})."
        f"\nSource: Cost of Credit for {table}.pdf."
    )


# Map USJ faculty codes to engineering-related keywords so that a query like
# "engineering fee at USJ" matches the ESIB row.
_USJ_FACULTY_ALIASES: dict[str, list[str]] = {
    "esib": ["engineering", "esib", "electrical", "electronic", "mechanical",
             "civil", "computer engineering", "structures", "soil",
             "artificial intelligence", "renewable energy",
             "telecommunications", "road safety", "manser", "data science"],
    "esar": ["architecture", "esar"],
    "inci": ["computer science", "inci", "information", "networks", "security"],
    "esiam": ["management", "esiam", "business"],
    "fmd":  ["dentistry", "fmd", "dental"],
    "fm":   ["medicine", "fm", "medical", "pharmacy", "biological"],
    "fp":   ["pharmacy", "fp", "pharmaceutical", "nutrition"],
    "fs":   ["sciences", "fs", "science"],
    "fdsp": ["law", "fdsp", "legal"],
    "fgm":  ["management", "fgm", "business administration", "mba"],
    "flsh": ["arts", "flsh", "humanities", "languages"],
    "iesav":["cinema", "iesav", "theater", "arts"],
    "issa": ["social", "issa", "sciences sociales"],
    "etib": ["biotechnology", "etib"],
    "isp":  ["political", "isp", "sciences politiques"],
    "iso":  ["optometry", "iso"],
    "iphy": ["physiotherapy", "iphy"],
    "ipm":  ["psychology", "ipm"],
    "ilo":  ["oriental", "ilo"],
    "fsr":  ["religious", "fsr"],
    "issr": ["religious", "issr"],
    "ieic": ["ieic"],
    "esmod":["fashion", "esmod", "mode"],
    "esf":  ["physical education", "esf", "sport"],
    "fsi":  ["information", "fsi"],
    "issp": ["public health", "issp"],
}


def _usj_match(row_name: str, q_norm: str) -> bool:
    """Return True when the USJ faculty code or one of its aliases appears in
    the normalised question."""
    code = _norm_prog(row_name)
    if code in q_norm:
        return True
    for fac_code, aliases in _USJ_FACULTY_ALIASES.items():
        if fac_code == code or code.startswith(fac_code):
            if any(_norm_prog(a) in q_norm for a in aliases):
                return True
    return False


def _deterministic_tuition_usj(
    question: str,
    docs,
    level: str | None,
) -> str | None:
    """Deterministic tuition answer for USJ's cost-of-credit tables.

    Two table layouts exist:
      - 1st cycle (undergraduate): 5 columns
        Institution | AED | US Dollars | Lebanese Pounds | Equivalent USD
      - 2nd cycle (graduate): 6 columns (Euros added)
        Institution | AED | Euros | US Dollars | Lebanese Pounds | Equivalent USD
    PDF extraction wraps long row names over several lines (see _usj_rows), so
    rows are reconstructed before matching. The US Dollars column is what most
    questions ask for; LBP is reported when requested.
    """
    q = question.lower()
    want_lbp = "lbp" in q or "lebanese pound" in q or "lebanese lira" in q
    want_usd = "usd" in q or "dollar" in q or "$" in q
    want_semester = "per semester" in q or "semester fee" in q or "average" in q
    q_norm = _norm_prog(question)
    q_words = _usj_row_words(question)

    best: tuple | None = None   # (row_name, usd, lbp, equiv, source, doc_level)
    best_score = -1
    for doc in docs:
        meta = doc.metadata
        if meta.get("doc_type") != "tuition" or meta.get("university") != "USJ":
            continue
        if level and meta.get("level") and meta.get("level") != level:
            continue
        for row_name, vals in _usj_rows(doc.page_content):
            if len(vals) == 4:
                # 1st cycle: name | AED | USD | LBP | Equiv
                usd, lbp, equiv = vals[1], vals[2], vals[3]
            elif len(vals) == 5:
                # 2nd cycle: name | AED | Euros | USD | LBP | Equiv
                usd, lbp, equiv = vals[2], vals[3], vals[4]
            else:
                continue
            if usd is None and lbp is None:
                continue
            if not _usj_match(row_name, q_norm):
                continue
            # Prefer the row naming the most question words (e.g. "Electrical and
            # Electronic Engineering" over a sibling ESIB row), then the longest.
            score = len(q_words & _usj_row_words(row_name))
            if score > best_score or (score == best_score and (
                    best is None or len(_norm_prog(row_name)) > len(_norm_prog(best[0])))):
                best = (row_name, usd, lbp, equiv,
                        meta.get("source", ""), meta.get("level", ""))
                best_score = score
    if best is None:
        # No specific faculty/program matched: report the level-wide range.
        return _usj_generic(docs, level, question)

    row_name, usd, lbp, equiv, src, _lv = best
    full_label = row_name.strip()

    year = "2025-2026"
    src_label = _pretty_source(src)

    if want_lbp and not want_usd and lbp is not None:
        credit_str = f"{_fmt_usj_num(lbp)} LBP"
    elif usd is not None:
        credit_str = f"${_fmt_usj_num(usd)} USD"
    elif lbp is not None:
        credit_str = f"{_fmt_usj_num(lbp)} LBP"
    else:
        return None

    if want_semester:
        # USJ only publishes per-credit fees; no average-per-semester figure.
        answer = (
            f"USJ ({full_label}) does not publish an average fee per semester. "
            f"The {year} cost of credit is {credit_str}. "
            f"To estimate a semester fee, multiply the credit fee by the number "
            f"of credits taken that semester."
        )
    else:
        # Show both USD and LBP by default when both are available.
        if usd is not None and lbp is not None and not want_lbp:
            credit_str_both = f"${_fmt_usj_num(usd)} USD plus {_fmt_usj_num(lbp)} LBP"
            answer = (
                f"USJ ({full_label}) tuition is {credit_str_both} per credit for {year}."
            )
        else:
            answer = (
                f"USJ ({full_label}) tuition is {credit_str} per credit for {year}."
            )
    # When the user asks for total cost / total to graduate, note that the
    # source only provides per-credit fees and the total depends on credits.
    q_low = question.lower()
    want_total = any(w in q_low for w in (
        "total cost", "total tuition", "total to graduate", "cost to graduate",
        "total program", "full program", "entire program", "overall cost",
    ))
    if want_total:
        answer += (
            f"\nThe source provides per-credit tuition only. The total program "
            f"cost depends on the number of required credits, which is not "
            f"listed in the indexed documents."
        )
    answer += f"\nSource: {src_label}."
    return answer


def _deterministic_tuition_liu(
    question: str, docs, level: str | None = None,
) -> str | None:
    """LIU's fee table is "| School | Undergraduate | Graduate |" with per-credit
    USD fees and "–" for missing levels:
        | School of Engineering | USD 215 | USD 285 |
    Match the school/program row and read the column for the requested level.
    """
    q = question.lower()
    q_norm = _norm_prog(question)
    want_lbp = "lbp" in q or "lebanese pound" in q or "lebanese lira" in q
    want_semester = "per semester" in q or "semester" in q
    if want_lbp:
        return None  # LIU table has no LBP per-credit column
    skip = {"school", "of", "the", "and", "ms", "in", "diploma", "bachelor",
            "undergraduate", "graduate", "freshman"}

    def parse(v: str) -> int | None:
        m = re.search(r"\$?\s*([\d,]+)", v.replace("–", "-"))
        return int(m.group(1).replace(",", "")) if m else None

    best = None  # (raw_name, undergrad_val, graduate_val, matched_token_count)
    for doc in docs:
        meta = doc.metadata
        if meta.get("doc_type") != "tuition" or meta.get("university") != "LIU":
            continue
        for line in doc.page_content.splitlines():
            if not line.lstrip().startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) != 3:
                continue
            name = cells[0]
            if not name or name.lower() in ("school", "fee title", "---"):
                continue
            key_toks = [w for w in re.findall(r"[a-z0-9]+", name.lower())
                        if w not in skip]
            if not key_toks:
                continue
            if not all(t in q_norm for t in key_toks):
                continue
            if best is None or len(key_toks) > best[3]:
                best = (name, cells[1], cells[2], len(key_toks))
    if best is None:
        # Generic level-wide question ("graduate tuition at LIU") with no
        # specific school/program: report the per-credit USD range for the level.
        if level is None:
            return None
        col = "graduate" if level == "graduate" else "undergraduate"
        idx = 2 if col == "graduate" else 1
        vals: list[tuple] = []
        for doc in docs:
            meta = doc.metadata
            if meta.get("doc_type") != "tuition" or meta.get("university") != "LIU":
                continue
            for line in doc.page_content.splitlines():
                if not line.lstrip().startswith("|"):
                    continue
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) != 3:
                    continue
                nm = cells[0]
                if not nm or nm.lower() in ("school", "fee title", "---"):
                    continue
                v = parse(cells[idx])
                if v is not None:
                    vals.append((v, nm))
        if not vals:
            return None
        lo = min(v for v, _ in vals)
        hi = max(v for v, _ in vals)
        if lo == hi:
            span = f"${lo}"
        else:
            span = f"${lo} to ${hi}"
        examples = ", ".join(
            f"{nm} ${v}" for v, nm in sorted(vals) if v in (lo, hi)
        )
        return (
            f"LIU {col} tuition ranges from {span} per credit depending on the "
            f"school or program (e.g. {examples})."
            f"\nSource: Tuition Fees — LIU."
        )

    name, ug, grad, _ = best

    if level == "graduate":
        primary, other, label = parse(grad), parse(ug), "graduate"
    else:
        primary, other, label = parse(ug), parse(grad), "undergraduate"
    if primary is None:
        if other is None:
            return None
        other_label = "graduate" if label == "undergraduate" else "undergraduate"
        return (
            f"LIU does not list a {label} tuition for {name} in the indexed "
            f"documents; the {other_label} fee is ${other} per credit."
            f"\nSource: Tuition Fees — LIU."
        )
    answer = f"LIU {name} tuition is ${primary} per credit for {label} studies."
    if want_semester:
        answer += " LIU charges per credit; there is no fixed semester fee."
    q_low = question.lower()
    want_total = any(w in q_low for w in (
        "total cost", "total tuition", "total to graduate", "cost to graduate",
        "total program", "full program", "entire program", "overall cost",
    ))
    if want_total:
        answer += (
            f"\nThe source provides per-credit tuition only. The total program "
            f"cost depends on the number of required credits, which is not "
            f"listed in the indexed documents."
        )
    answer += "\nSource: Tuition Fees — LIU."
    return answer


_LEVELISH_NAMES = {"master", "phd", "diploma", "masterwiththesis",
                   "masterwithproject", "teachingdiploma"}


def _deterministic_tuition_bau_grad(question: str, docs, level: str | None) -> str | None:
    """Deterministic BAU graduate-tuition answer from the 9-column fee table.

    The BAU graduate PDF lays out rows as
    ``| Program | note | credits | USD/cr | LBP/cr | thesis USD | thesis LBP | total USD | total LBP |``
    (8-column parser in _deterministic_tuition cannot read it). The faculty
    section ("ENGINEERING", "MEDICINE", ...) appears as a plain heading line
    above each group and is captured for scoping. Matches a specific program
    name first, then a faculty section, then falls back to the per-credit range
    across the queried level so generic "how much is a master's" questions get a
    deterministic answer instead of LLM table-narration.
    """
    if level == "undergraduate":
        return None
    q_low = re.sub(r"[^a-z\s]", " ", question.lower())
    q_norm = _norm_prog(question)
    rows = []  # (norm_name, raw_name, section, crs, usd, lbp, tot_usd, src)
    for doc in docs:
        meta = doc.metadata
        if meta.get("doc_type") != "tuition":
            continue
        if meta.get("university") and meta.get("university") != "BAU":
            continue
        section = ""
        for line in doc.page_content.splitlines():
            t = line.strip()
            if not t.startswith("|"):
                up = t.upper()
                if (len(up) >= 3 and re.fullmatch(r"[A-Z][A-Z &()-]+", up)
                        and not any(w in up for w in (
                            "FEES", "USD", "LBP", "COURSES", "CRS", "ACADEMIC",
                            "UNIVERSITY", "STUDENT", "BEIRUT"))):
                    section = up
                continue
            cells = [c.strip() for c in t.strip("|").split("|")]
            if len(cells) != 9:
                continue
            vals = []
            ok = True
            for c in cells[2:]:
                # "." is used as a thousands separator in this PDF ("8.664").
                digits = re.sub(r"[,\s.]", "", c)
                if digits == "":
                    vals.append(None)
                elif re.fullmatch(r"\d+", digits):
                    vals.append(int(digits))
                else:
                    ok = False
                    break
            if not ok or len(vals) != 7:
                continue
            crs, usd, lbp, _tu, _tl, tot_usd, tot_lbp = vals
            if usd is None and lbp is None:
                continue
            name = cells[0] or cells[1]
            if name:
                rows.append((_norm_prog(name), name, section, crs, usd, lbp,
                             tot_usd, meta.get("source", "")))
    if not rows:
        return None

    # 1) Specific program name (ignore bare level labels like "Master").
    prog_matches = []
    _stop = {"for", "the", "and", "in", "of", "with", "to", "a", "on", "from"}
    # A generic question like "BAU engineering tuition for 15 credits" carries no
    # graduate intent: only consult the graduate table when the question names a
    # graduate level/degree, otherwise a faculty-token hit ("engineering")
    # hijacks the answer onto the graduate table (Q27 regression).
    grad_intent = (
        level == "graduate"
        or any(t in q_low for t in (
            "graduate", "master", "masters", "phd", "doctor", "doctoral",
            "mba", "msc", "meng", "march", "dpt", "llm"))
    )
    for r in rows:
        if not r[0] or r[0] in _LEVELISH_NAMES:
            continue
        if r[0] in q_norm:
            prog_matches.append((r, 0, -len(r[0])))
        elif grad_intent:
            # Partial/acronym match: a distinctive word of the row name inside
            # the query ("mba" matches "MBA (For Business Graduates)").
            row_tokens = [t for t in re.findall(r"[a-z0-9]{3,}", r[1].lower())
                          if t not in _stop]
            hit = next((t for t in row_tokens if t in q_norm), None)
            if hit:
                prog_matches.append((r, 1, len(r[0])))
    prog_matches.sort(key=lambda x: (x[1], x[2]))
    cand = [r for r, _s, _k in prog_matches]
    # A specific program is answerable even without an explicit level; section
    # and level-wide scoping only apply to "graduate"-level questions so that
    # e.g. "BAU engineering tuition" (no level) stays on the undergraduate table.
    if cand:
        label = "graduate"
    elif level != "graduate":
        return None
    else:
        label = "graduate"
    label = "graduate"
    # 2) Faculty section scoping (e.g. "engineering master's").
    if not cand:
        sections = sorted({r[2] for r in rows if r[2]})
        sec = next((s for s in sections if _norm_prog(s) in q_norm or
                    any(_norm_prog(s) in _norm_prog(k) for k in
                        ("engineering", "business", "human", "pharmac",
                         "dentistry", "medicine", "law", "arch", "science")
                        if _norm_prog(k) in q_norm)), None)
        if sec:
            label = sec.title()
            cand = [r for r in rows if r[2] == sec]
    # 3) Level-word scoping ("master's"/"phd" questions).
    if not cand:
        if "master" in q_norm:
            cand = [r for r in rows if "master" in r[0]]
            label = "master's"
        elif "phd" in q_norm:
            cand = [r for r in rows if "phd" in r[0]]
            label = "PhD"
        else:
            cand = rows
    if not cand:
        return None
    # Within a section, prefer rows matching the queried level word.
    if "master" in q_norm:
        narrowed = [r for r in cand if "master" in r[0]]
        if narrowed:
            cand = narrowed
    elif "phd" in q_norm:
        narrowed = [r for r in cand if "phd" in r[0]]
        if narrowed:
            cand = narrowed

    field = _tuition_field(question)
    want_lbp = "lbp" in q_low or "lebanese pound" in q_low or "lebanese lira" in q_low
    src = cand[0][7]
    single = len(cand) == 1
    if single:
        _, raw, _sec, crs, usd, lbp, tot_usd, _ = cand[0]
        if field == "credits" and crs is not None:
            answer = f"BAU {raw} requires {crs} total credits for 2026-2027."
        elif field == "total" and tot_usd is not None:
            answer = f"BAU {raw} full-program tuition is ${tot_usd:,} for 2026-2027."
        elif field == "semester":
            answer = (f"BAU {raw} tuition is ${usd} per credit for 2026-2027; "
                      f"BAU charges per credit with no fixed semester fee.")
        elif want_lbp and lbp is not None:
            answer = f"BAU {raw} tuition is {lbp:,} LBP per credit for 2026-2027."
        elif usd is not None and lbp is not None:
            answer = f"BAU {raw} tuition is ${usd} USD plus {lbp:,} LBP per credit for 2026-2027."
        elif usd is not None:
            answer = f"BAU {raw} tuition is ${usd} per credit for 2026-2027."
        else:
            return None
    else:
        if field == "credits":
            crs_all = [r[3] for r in cand if r[3] is not None]
            if not crs_all:
                return None
            answer = (f"BAU {label} programs range from {min(crs_all)} to "
                      f"{max(crs_all)} total credits.")
        elif field == "total":
            tot_all = [r[6] for r in cand if r[6] is not None]
            if not tot_all:
                return None
            answer = (f"BAU {label} full-program tuition ranges from "
                      f"${min(tot_all):,} to ${max(tot_all):,}.")
        elif want_lbp:
            lbp_all = [r[5] for r in cand if r[5] is not None]
            if not lbp_all:
                return None
            answer = (f"BAU {label} tuition ranges from {min(lbp_all):,} to "
                      f"{max(lbp_all):,} LBP per credit, depending on the program.")
        else:
            # Multi-row tuition question. When the rows split cleanly into
            # Master's and PhD with a single per-credit rate each, give the
            # exact breakdown instead of a bare $min-$max range (Q31: BAU
            # graduate Engineering bills 341 USD + 16,445,000 LBP per credit
            # for Master's and 319 USD + 15,320,000 LBP per credit for PhD).
            by_kind: dict[str, list] = {}
            for r in cand:
                low = r[1].lower()
                if "phd" in low:
                    by_kind.setdefault("PhD programs", []).append(r)
                elif "master" in low:
                    by_kind.setdefault("Master's programs", []).append(r)
                else:  # MBA / DBA / MArch / DPT: no clean kind split
                    by_kind.setdefault("", []).append(r)
            parts: list[str] = []
            for kind, rows in by_kind.items():
                rates = {(r[4], r[5]) for r in rows
                         if r[4] is not None or r[5] is not None}
                if not kind or len(rates) != 1:
                    parts = []
                    break
                usd, lbp = next(iter(rates))
                if usd is not None and lbp is not None:
                    parts.append(
                        f"{usd} USD plus {lbp:,} LBP per credit for {kind}")
                elif usd is not None:
                    parts.append(f"{usd} USD per credit for {kind}")
                else:
                    parts.append(f"{lbp:,} LBP per credit for {kind}")
            if len(parts) >= 2:
                if label == "graduate":
                    degree = "graduate tuition"
                elif label in ("master's", "PhD"):
                    degree = f"{label} tuition"
                else:
                    degree = f"graduate {label} tuition"
                answer = (f"For the 2026-2027 academic year at Beirut Arab "
                          f"University, {degree} is billed at a rate of "
                          f"{', and '.join(parts)}.")
                if src:
                    answer += f"\nSource: {_pretty_source(src)}."
                return answer
            usd_all = [r[4] for r in cand if r[4] is not None]
            if not usd_all:
                return None
            if min(usd_all) == max(usd_all):
                answer = (f"BAU {label} tuition is ${usd_all[0]} per credit "
                          f"for 2026-2027.")
            else:
                answer = (f"BAU {label} tuition ranges from ${min(usd_all)} to "
                          f"${max(usd_all)} per credit, depending on the program.")
    if src:
        answer += f"\nSource: {_pretty_source(src)}."
    return answer


def _deterministic_tuition_bou(question: str, docs, level: str | None) -> str | None:
    """Deterministic BOU tuition answer from the 3-column fee table.

    BOU publishes one table holding BOTH levels per row::

        | Program | Undergraduate | Graduate |
        | Engineering | 535 USD & | 545 USD & |

    The USD-per-credit value is read from the requested level's column, so a
    "programs vs tuition" question can never pull the fee into the program
    list or vice versa. Returns None when no row/rate matches.
    """
    q_norm = _norm_prog(question)
    q_low = re.sub(r"[^a-z\s]", " ", question.lower())
    rows = []  # (norm_name, raw_name, ug_usd, grad_usd, src)
    for doc in docs:
        meta = doc.metadata
        if meta.get("doc_type") != "tuition":
            continue
        if meta.get("university") and meta.get("university") != "BOU":
            continue
        for line in doc.page_content.splitlines():
            t = line.strip()
            if not t.startswith("|"):
                continue
            cells = [c.strip() for c in t.strip("|").split("|")]
            if len(cells) != 3 or not cells[0]:
                continue
            if cells[0].lower() in ("program", "---", "tuition fees"):
                continue
            nums = []
            for c in cells[1:]:
                # Per-credit cells carry a "&" continuation marker; flat yearly
                # fees ("48,000 USD") live in separate tables and must not be
                # read as per-credit rates.
                m = re.search(r"([\d,]+)\s*USD\s*&", c)
                nums.append(int(re.sub(r"[,\s]", "", m.group(1))) if m else None)
            if not any(nums):
                continue
            rows.append((_norm_prog(cells[0]), cells[0], nums[0], nums[1],
                         meta.get("source", "")))
    if not rows:
        return None

    # Specific program match (full name, then distinctive tokens like
    # "engineering"/"business"/"health").
    matches = []
    for r in rows:
        if r[0] in q_norm:
            matches.append((r, 0, -len(r[0])))
        else:
            toks = [t for t in re.findall(r"[a-z0-9]{3,}", r[1].lower())
                    if t not in ("for", "the", "and", "of", "with", "campus")]
            hit = next((t for t in toks if t in q_norm), None)
            if hit:
                matches.append((r, 1, len(r[0])))
    matches.sort(key=lambda x: (x[1], x[2]))
    want_lbp = "lbp" in q_low or "lebanese" in q_low
    if matches:
        r = matches[0][0]
        _, raw, ug, grad, src = r
        if level == "graduate":
            if grad is not None:
                answer = (f"BOU {raw} graduate tuition is ${grad} per credit "
                          f"for 2026-2027.")
            elif ug is not None:
                answer = (f"BOU lists no graduate fee for {raw}; the "
                          f"undergraduate rate is ${ug} per credit.")
            else:
                return None
        elif ug is not None:
            if grad is not None:
                answer = (f"BOU {raw} tuition is ${ug} per credit (undergraduate) "
                          f"and ${grad} per credit (graduate) for 2026-2027.")
            else:
                answer = f"BOU {raw} tuition is ${ug} per credit for 2026-2027."
        elif grad is not None:
            answer = (f"BOU {raw} graduate tuition is ${grad} per credit "
                      f"for 2026-2027.")
        else:
            return None
        if src:
            answer += f"\nSource: {_pretty_source(src)}."
        return answer

    # Generic: per-credit range for the requested level.
    col = 3 if level == "graduate" else 2
    vals = sorted({r[col] for r in rows if r[col] is not None})
    if not vals:
        return None
    label = "graduate" if level == "graduate" else "undergraduate"
    if vals[0] == vals[-1]:
        span = f"${vals[0]:,}"
    else:
        span = f"${vals[0]:,} to ${vals[-1]:,}"
    src = rows[0][4]
    answer = (f"BOU {label} tuition ranges from {span} per credit, "
              f"depending on the program.")
    if src:
        answer += f"\nSource: {_pretty_source(src)}."
    return answer


def _deterministic_tuition(question: str, docs, uni: str, level: str | None = None) -> str | None:
    """Deterministic tuition answer from fee tables.

    Handles BAU-style 8-column tables, USJ-style 5-column cost-of-credit
    tables, and LIU's 3-column school fee table. Matches the program/institution
    name in the first cell against the question and reads the requested column
    directly, so the LLM can never mis-map columns or hallucinate values.
    Returns None when no matching row is found (falls back to the LLM path).
    """
    # --- USJ path (5-column cost-of-credit tables) ---
    if uni == "USJ":
        return _deterministic_tuition_usj(question, docs, level)

    # --- LIU path (3-column "School | Undergraduate | Graduate" table) ---
    if uni == "LIU":
        return _deterministic_tuition_liu(question, docs, level)

    # --- BAU / other universities (8-column tables) ---
    if uni == "BAU":
        grad_ans = _deterministic_tuition_bau_grad(question, docs, level)
        if grad_ans is not None:
            return grad_ans
    if uni == "BOU":
        bou_ans = _deterministic_tuition_bou(question, docs, level)
        if bou_ans is not None:
            return bou_ans
    q_norm = _norm_prog(question)
    rows = []  # (norm_name, raw_name, doc_level, source, nums)
    for doc in docs:
        meta = doc.metadata
        if meta.get("doc_type") != "tuition":
            continue
        if uni and meta.get("university") and meta.get("university") != uni:
            continue
        for line in doc.page_content.splitlines():
            if not line.lstrip().startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) != 8:
                continue
            nums = []
            ok = True
            for c in cells[1:]:
                digits = re.sub(r"[,\s]", "", c)
                if digits == "":
                    nums.append(None)
                elif re.fullmatch(r"\d+", digits):
                    nums.append(int(digits))
                else:
                    ok = False
                    break
            if not ok or len(nums) != 7:
                continue
            if cells[0]:
                rows.append((
                    _norm_prog(cells[0]), cells[0], meta.get("level"),
                    meta.get("source"), nums,
                ))
    if not rows:
        return None
    matches = [r for r in rows if r[0] and r[0] in q_norm]
    if not matches:
        # Generic level-wide question ("how much does a master's cost at BAU")
        # with no specific program name: report the per-credit range across the
        # level's programs instead of falling into the rambling LLM path.
        per_credit = []
        for _norm, _raw, doc_level, _src, nums in rows:
            if doc_level and level and doc_level != level:
                continue
            if nums[3] is not None:
                per_credit.append((nums[3], _raw))
        if not per_credit:
            return None
        vals = sorted({v for v, _ in per_credit})
        lo, hi = vals[0], vals[-1]
        if lo == hi:
            span = f"${lo:,} per credit"
        else:
            span = f"${lo:,} to ${hi:,} per credit"
        examples = ", ".join(sorted({r for v, r in per_credit if v in (lo, hi)}))
        label = level or "undergraduate"
        answer = (f"BAU {label} tuition ranges from {span}, depending on the "
                  f"program (e.g. {examples}).")
        return answer
    # Prefer the longest name match, then the level the question asked for.
    matches.sort(key=lambda r: (len(r[0]), r[2] == level), reverse=True)
    _, raw_name, _lv, src, nums = matches[0]
    if not any(nums):
        return None
    field = _tuition_field(question)
    prog = _display_name(raw_name, question)
    if field == "credits":
        if nums[2] is None:
            return None
        total, fac, uni_c = nums[2], nums[0], nums[1]
        answer = (f"BAU {prog} requires {total} total credits "
                  f"({fac} faculty + {uni_c} university) for graduation in 2026-2027.")
    elif field == "total":
        answer = _total_tuition(question, docs, src, prog, nums)
        if answer is None:
            return None
    elif field == "lbp_credit":
        if nums[4] is not None:
            answer = f"BAU {prog} tuition is {nums[4]:,} LBP per credit for 2026-2027."
        elif nums[6] is not None:
            answer = (f"BAU {prog} lists no per-credit fee in LBP for 2026-2027; the "
                      f"average fee per semester is {nums[6]:,} LBP.")
        else:
            return None
    elif field == "semester":
        q = question.lower()
        want_lbp = "lbp" in q or "lebanese pound" in q or "lebanese lira" in q
        want_usd = "usd" in q or "dollar" in q or "$" in q
        usd, lbp = nums[5], nums[6]
        if usd is None and lbp is None:
            return None
        if want_lbp and not want_usd and lbp is not None:
            answer = f"BAU {prog} average fee per semester is {lbp:,} LBP for 2026-2027."
        elif usd is not None:
            answer = f"BAU {prog} average fee per semester is ${usd:,} for 2026-2027."
        else:
            answer = f"BAU {prog} average fee per semester is {lbp:,} LBP for 2026-2027."
        # The semester figure is the average for the listed credit load; actual
        # cost scales with the number of credits registered.
        if nums[3] is not None:
            answer += (f" This is the average for the listed credit load; your actual "
                       f"semester cost depends on the number of credits you register "
                       f"for (${nums[3]} per credit).")
    elif field == "credit_total":
        n_match = re.search(r"(?:for\s+)?(\d{1,3})\s+credits?\b", question.lower())
        if not n_match:
            return None
        n = int(n_match.group(1))
        if nums[3] is None:
            return None
        usd_total = nums[3] * n
        lbp_total = nums[4] * n if nums[4] is not None else None
        parts = [f"{n} credits x ${nums[3]} = ${usd_total:,}"]
        if lbp_total is not None:
            parts.append(f"{n} credits x {nums[4]:,} LBP = {lbp_total:,} LBP")
        answer = f"BAU {prog} tuition for {n} credits: {'; '.join(parts)} for 2026-2027."
    else:
        if nums[3] is not None:
            usd_part = f"${nums[3]}"
            lbp_part = f" plus {nums[4]:,} LBP" if nums[4] is not None else ""
            answer = f"BAU {prog} tuition is {usd_part}{lbp_part} per credit for 2026-2027."
            n_match = re.search(r"\bfor\s+(\d{1,3})\s+credits?\b", question.lower())
            if n_match:
                n = int(n_match.group(1))
                lbp_total = f" ({nums[4] * n:,} LBP)" if nums[4] is not None else ""
                answer = (f"BAU {prog} tuition is {usd_part}{lbp_part} per credit for "
                          f"2026-2027; {n} credits cost about ${nums[3] * n:,}{lbp_total}.")
        elif nums[5] is not None:
            answer = (f"BAU {prog} lists no per-credit fee for 2026-2027; the average "
                      f"fee per semester is {nums[5]:,} USD ({nums[6]:,} LBP).")
        else:
            return None
    if src:
        answer += f"\nSource: {_pretty_source(src)}."
    return answer


def trim_answer(text: str) -> str:
    """Cut leading narration from a model answer when a marker is found.

    Keeps only the first paragraph after the last marker so any trailing
    narration after the conclusion is dropped too. Also strips stray
    <think> tags that qwen3 occasionally emits. Falls back to the full
    text when the tail still looks like narration.
    """
    text = re.sub(r"</?think>", "", text)
    low = text.lower()
    best = -1
    for m in ANSWER_MARKERS:
        idx = low.rfind(m)
        if idx > best:
            best = idx
    if best < 0:
        return text
    tail = text[best:]
    for m in ANSWER_MARKERS:
        if tail.lower().startswith(m):
            tail = tail[len(m):].lstrip(": \n")
            break
    # Drop filler words qwen3 sometimes places right after the marker.
    for filler in ("straightforward: ", "straightforward ", "clearly: ", "clearly ",
                   "definitely: ", "definitely ", "simply: ", "simply ", "that ",
                   "that is: ", "that is "):
        if tail.lower().startswith(filler):
            tail = tail[len(filler):]
            break
    if any(h in tail.lower() for h in NARRATION_HINTS):
        return text
    first_para = tail.split("\n\n", 1)[0].strip().strip("\"'")
    return first_para if len(first_para) >= 5 else text


def _clean_program_name(name: str) -> str:
    """Normalize catalog artifacts like "Master in 2. Master of Science in X".

    The BAU catalog writes "### Master in 2. Master of Science in Architecture".
    Keep the real program name and drop the "Master in <n>." prefix, while
    preserving genuine names like "Master in Business Administration".
    """
    name = re.sub(r"^\d+\.\s+", "", name.strip())
    m = re.match(
        r"^(master|march|msc|phd|bachelor|diploma|doctor)\s+in\s+(?:\d+\.\s*)?(.+)$",
        name,
        re.IGNORECASE,
    )
    if m:
        rest = m.group(2).strip()
        rest_words = rest.split()
        if (
            rest_words
            and rest_words[0][0].isupper()
            and (
                rest_words[0].lower() in ("master", "march", "msc", "ms", "phd",
                                          "bachelor", "diploma", "doctor", "meng")
                or " of " in rest.lower()
                or " in " in rest.lower()
            )
        ):
            name = rest
    # Strip qwen3's annotation suffixes like "(Master program)" / "(PhD program)".
    name = re.sub(r"\s*\([^)]*(master|phd|bachelor|diploma) program\)\s*$", "", name,
                  flags=re.IGNORECASE)
    name = re.sub(r"\s*[-–]\s*\d+(?:\.\d+)?\s*credits?\s*$", "", name, flags=re.IGNORECASE)
    name = re.split(r"\s+\(under\s+", name)[0]
    name = name.strip().rstrip(" -")
    # Drop a truncated tail (e.g. "Diploma in Constructional Law (D" hit the cap).
    if "(" in name and ")" not in name:
        name = name.split("(")[0].strip()
    return name


def _clean_annotated(name: str) -> str | None:
    """De-noise qwen3's annotated bullets like:
    `Master of Science in Architecture" -> This is a program: "Master of Science...`
    Keep the quoted program name; drop items the model marks "skip".
    """
    low = name.lower()
    if any(w in low for w in (
        "skip", "ignore", "not a program", "not a master", "not a phd", "not a diploma",
        "drop", "doesn't match", "does not match", "not included", "out of scope",
        "one bullet", "output only", "do not", "rules", "instructions",
    )):
        return None
    narration = ("in the first source", "in the second source", "in the third source",
                 "the first source", "the second source", "the third source",
                 "the context", "as we can", "let me", "this is", "source:",
                 "note:", "based on", "looking at")
    if " -> " in name:
        left = name.split(" -> ")[0].strip().strip("\"'").strip()
        if not left or any(p in left.lower() for p in narration):
            return None
        return left
    if any(p in low for p in narration):
        return None
    return name


def _extract_program_list(text: str) -> str | None:
    """Pull a clean bulleted program list out of a (possibly narrated) answer.

    qwen3 often rambles before and after the list; this keeps only the bullet
    items and the "Source:" line, so the final output is a clean list even when
    the raw model text is messy. Returns None if no list was produced.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    if "couldn't find this information" in text.lower():
        source = next((ln for ln in lines if ln.lower().startswith("source:")), None)
        ans = "I couldn't find this information in the available official sources."
        return ans + (f"\n\n{source}" if source else "")

    out = []
    seen = set()
    in_list = False
    source = None
    bad = ("note", "the context", "then a ", "then the ", "so we have", "which is",
           "but the", "however", "we are looking", "we need to", "table", "section",
           "just a ", "in other words", "i think", "probably", "maybe", "with thesis",
           "with project", "with research", "specialization:", "under the", "for the",
           "such as", "depending on")
    bad_head_phrases = ("let me", "let's", "the context", "another source", "source ",
                        "re-read", "it lists", "lists the", "so we", "i'll", "i see",
                        "as we can", "it looks", "this shows", "that's", "based on",
                        "looking at", "going to", "here is", "here are", "the next",
                        "the other", "in the context", "in the source",
                        "how to interpret", "how to read", "in the cost of credit")
    bad_head_words = {"first", "second", "third", "next", "then", "but", "also",
                      "lastly", "finally", "note", "so", "thus", "hence", "now"}
    group_hint = ("faculty", "school", "department", "college", "institute", "center",
                  "engineering", "architecture", "science", "sciences", "medicine",
                  "medical", "dentistry", "dental", "pharmacy", "nursing", "health",
                  "business", "arts", "law", "education", "technology", "information",
                  "human", "social", "design", "built", "economics", "agriculture",
                  "computer", "sport", "music", "liberal")
    for ln in lines:
        if not ln:
            continue
        if ln.lower().startswith("source:"):
            source = ln
            continue
        if re.match(r"^[-*•]\s+", ln):
            in_list = True
            name = re.sub(r"^[-*•]\s+", "", ln).strip(" \t.\"'")
            name = _clean_annotated(name)
            if name is None:
                continue
            name = _clean_program_name(name)
            key = name.lower()
            if not name or "**" in name or any(b in key for b in bad):
                continue
            if key not in seen:
                seen.add(key)
                out.append(f"• {name}")
        elif in_list and re.match(r"^[A-Za-z&()\- ]{1,60}:$", ln):
            head = ln.rstrip(":").strip()
            hk = head.lower()
            if hk in seen or not head:
                continue
            if any(p in hk for p in bad_head_phrases):
                continue
            if hk in bad_head_words:
                continue
            if len(hk) > 40 and not any(g in hk for g in group_hint):
                continue
            if hk.split()[0][0].islower() and len(hk.split()) > 3:
                continue
            seen.add(hk)
            out.append(f"**{head}**")
    if not any(o.startswith("• ") for o in out):
        return None
    text_out = "\n".join(out)
    if source:
        text_out += f"\n\n{source}"
    return text_out


def _degree_kind(name: str) -> str | None:
    """Classify a program name as master/phd/diploma/bachelor or None."""
    low = name.lower()
    if re.search(r"\b(master|march|msc|meng|mba|llm|ms in|ma in|m\.s\.|m\.a\.)\b", low):
        return "master"
    if re.search(r"\bphd\b|doctor|doctoral", low):
        return "phd"
    if "diploma" in low:
        return "diploma"
    if re.search(r"\bbachelor|\bb\.s\.|\bb\.a\.|\bb\.eng|\bb\.arch|\bb\.f\.a\.|\bbsc\b|\bba\b|\bbs\b", low):
        return "bachelor"
    return None


# BOU catalogs tabulate programs as "| Major | Degrees |" rows where the degree
# cell holds abbreviations ("BS", "BS, TD, MS", "B.ARCH. M.ARCH", "U.D.T", ...).
_BOU_DEGREES = {
    "bs": "bachelor", "bsc": "bachelor", "ba": "bachelor", "bfa": "bachelor",
    "bba": "bachelor", "barch": "bachelor", "bd": "bachelor", "bls": "bachelor",
    "ms": "master", "ma": "master", "mba": "master", "mfa": "master",
    "march": "master", "mls": "master", "mmcm": "master", "mcbt": "master",
    "md": "phd", "phd": "phd", "dues": "diploma", "udt": "bachelor",
}


def _abbr_degree_kind(abbr: str) -> str | None:
    """Classify a BOU-style degree cell ("BS, TD, MS") by its abbreviations.
    Rows offering several degrees report the graduate one (so a "B.ARCH.
    M.ARCH" row stays visible for master queries, while a bare "BS" row is
    not listed for them)."""
    parts = re.findall(r"[a-z]+", re.sub(r"\.", "", abbr).lower())
    kinds = {_BOU_DEGREES[p] for p in parts if p in _BOU_DEGREES}
    if "master" in kinds or "phd" in kinds:
        return "master" if "master" in kinds else "phd"
    if "diploma" in kinds:
        return "diploma"
    if "bachelor" in kinds:
        return "bachelor"
    return None


def _combine_degree(degree: str, item: str) -> str:
    """Join a LAU-style degree line ("Bachelor of Science (B.S.) in") with its
    bullet item ("Nursing") into "Bachelor of Science in Nursing"."""
    d = re.sub(r"\([^)]*\)", "", degree).strip()
    d = re.sub(r"\s+in\s*$", "", d).strip()
    return re.sub(r"\s+", " ", f"{d} in {item}").strip()


def _extract_programs_deterministic(
    docs: list, tokens: list[str], level: str | None, query: str,
    phrase: str | None = None,
) -> str | None:
    """Extract a clean program list straight from the retrieved chunks.

    qwen3 is too variable to trust for list formatting, so program-listing
    queries are answered deterministically from the source text (catalog
    headings, LAU school+bullet sections, USJ credit bullets, BAU tuition
    table rows), filtered by the query's program tokens and level.
    `phrase` (normalized program name, e.g. "computer engineering") narrows
    the list to programs whose words are all present, for comparison
    questions ("Compare Computer Engineering at BOU and LIU.").
    Returns formatted bullet lines with source names, or None if the
    pattern set did not yield enough items (caller then falls back to the LLM).
    """
    qlow = query.lower()
    want_undergrad = level == "undergraduate" or bool(re.search(r"\b(under(?:grad)?|bachelor)\b", qlow))
    want_master = bool(re.search(r"\bmaster", qlow)) and not want_undergrad
    want_phd = bool(re.search(r"\bphd\b", qlow)) and not want_undergrad
    want_grad = level == "graduate" or bool(re.search(r"\bgraduate\b", qlow))
    level_tokens = {"master", "phd", "bachelor", "diploma"}
    filt = [t for t in tokens if t not in level_tokens]

    def allowed(kind: str | None) -> bool:
        if kind is None:
            return True
        if want_undergrad:
            # "bachelor" named programs + unlabelled table rows (kind=None caught above)
            return kind == "bachelor"
        if want_master:
            return kind == "master"
        if want_phd:
            return kind == "phd"
        if want_grad:
            return kind in ("master", "phd", "diploma")
        return True

    out: list[str] = []
    seen: set[str] = set()
    used_sources: set[str] = set()
    used_full: set[str] = set()
    group: str | None = None
    last_group: object = object()
    current_degree: str | None = None
    skip_section = False
    current_src = ""

    def add_item(name: str, kind_hint: str | None = None) -> None:
        nonlocal last_group
        if skip_section:
            return
        name = _clean_program_name(name)
        name = re.sub(r"[\x00-\x1f\x7f\xa0]", " ", name)
        name = re.sub(r"\s*[-–]\s*\d+(?:\.\d+)?\s*credits?\s*$", "", name, flags=re.IGNORECASE)
        name = re.split(r"\s+\(under\s+", name)[0].strip()
        name = re.sub(r"\s+\d+\s*$", "", name)
        name = re.sub(r"\s*-\s*program is closed.*$", "", name, flags=re.IGNORECASE)
        name = re.sub(r"\s+", " ", name).strip()
        if (not name or len(name) > 70 or "with emphasis" in name.lower()
                or name.lower() in ("minors", "non-degree programs")
                or re.search(r"\bin\s*$", name, re.IGNORECASE)):
            return
        kind = kind_hint or _degree_kind(name)
        if not allowed(kind):
            return
        if filt and not any(t in name.lower() for t in filt):
            return
        if phrase is not None:
            p_words = phrase.split()
            n_words = set(name.lower().split())
            if not all(w in n_words for w in p_words):
                return
        key = name.lower()
        if key in seen:
            return
        seen.add(key)
        if group != last_group:
            if group:
                out.append(f"**{group}**")
            last_group = group
        out.append(f"• {name}")
        if current_src:
            used_sources.add(current_src)
            if doc_full_src:
                used_full.add(doc_full_src)

    for doc in docs:
        # LIU catalogs are indexed with level='both', so a plain-name row like
        # "| Biomedical Engineering | 108 |" appears in BOTH the graduate and
        # undergraduate catalogs. When the query names a level, skip chunks
        # whose resolved level contradicts it (undeterminable chunks are kept).
        doc_level = _resolve_level(doc.metadata, doc.page_content)
        if want_undergrad and doc_level == "graduate":
            continue
        if want_grad and doc_level == "undergraduate":
            continue
        doc_full_src = doc.metadata.get("source", "")
        current_src = doc_full_src.split("\\")[-1].split("/")[-1]
        group = None
        last_group = object()
        current_degree = None
        skip_section = False
        for line in doc.page_content.splitlines():
            raw = line.strip()
            if not raw:
                continue
            if raw.startswith("####"):
                body = re.sub(r"^#+\s*", "", raw).strip()
                if "Department" in body:
                    group = body.replace("Department", "").strip(" \xa0–- ")
                    current_degree = None
                    skip_section = False
                continue
            if raw.startswith("###"):
                body = re.sub(r"^#+\s*", "", raw).strip()
                if re.search(
                    r"\b(master|phd|bachelor|diploma|doctor|march|msc|meng|mba|llm)\s+in\b",
                    body, re.IGNORECASE,
                ):
                    add_item(body)
                continue
            if raw.startswith("##"):
                body = re.sub(r"^#+\s*", "", raw).strip()
                bl = body.lower()
                if bl in ("minors", "non-degree programs", "non-degree") \
                        or bl.startswith(("non-degree", "faculties", "concentrations")):
                    skip_section = True
                    continue
                if body and body.lower() not in (
                    "beirut", "debbieh", "announcement", "dates and deadlines",
                    "required documents", "additional documents", "results", "home",
                    "admissions requirements", "application requirements",
                ):
                    group = body
                current_degree = None
                skip_section = False
                continue
            if raw.lower() in ("minors", "non-degree programs", "non-degree"):
                skip_section = True
                continue
            # LAU-style degree line, e.g. "Bachelor of Science (B.S.) in"
            m = re.match(r"^(.{3,80}?)\s+in\s*$", raw)
            if m and re.search(r"\b(bachelor|master)\s+of\b", m.group(1), re.IGNORECASE):
                current_degree = m.group(1).strip()
                continue
            if re.match(r"^[-•]\s+", raw):
                item = re.sub(r"^[-•]\s+", "", raw).strip()
                if current_degree:
                    add_item(_combine_degree(current_degree, item))
                else:
                    add_item(item)
                continue
            if "•" in raw:
                for seg in re.findall(r"•\s*([^|•]+)", raw):
                    seg = seg.strip()
                    if seg:
                        add_item(seg)
                continue
            if raw.startswith("|"):
                cells = [c.strip() for c in raw.split("|")]
                cells = [c for c in cells if c]
                if cells:
                    first = cells[0]
                    if first.lower().startswith(("faculty", "university", "minimum",
                                                 "required", "new students", "total",
                                                 "credit hour", "freshman", "major",
                                                 "---", "program")):
                        continue
                    numerics = sum(
                        1 for c in cells[1:]
                        if re.fullmatch(r"[\d,.\s$LBPUSD]*", c.replace(" ", ""))
                    )
                    if len(cells) >= 4 and numerics >= 3:
                        add_item(first)
                    elif len(cells) == 2 and re.fullmatch(r"\d+", cells[1]):
                        # LIU-style split row: | Program Name | 108 |
                        # (PDF links appear on subsequent lines, not on this row)
                        add_item(first)
                    elif len(cells) == 2 and _abbr_degree_kind(cells[1]):
                        # BOU-style row: | Civil Engineering | BS |. The degree
                        # cell classifies the level; sub-rows ("M.S Tracks:",
                        # "- Structural") are not programs.
                        if (not re.match(r"^(?:m\.?s|m\.?a|phd|diploma)[\s\S]*:$", first)
                                and "track" not in first.lower()
                                and not first.startswith("-")):
                            add_item(first, kind_hint=_abbr_degree_kind(cells[1]))
                continue
            m2 = re.search(r"\bBachelor of (Engineering|Science|Arts)[^|]{5,110}", raw, re.IGNORECASE)
            if m2:
                cand = re.split(r",|\s+Concentration", m2.group(0))[0].strip(" .;:")
                add_item(cand)
        # USJ-style catalogs wrap each program cell across several lines inside a
        # markdown table ("| School of Engineering of Beirut (ESIB) | Bachelor of
        # Engineering in\nComputer and Communications\nEngineering, CCE (CST)* |").
        # A per-line scan never sees the full name, so scan each table cell whole.
        for m in re.finditer(
            r"\|[^\n|]*?\b(?:Bachelor of|Bachelor in|Master of|Master in|MSc in|MEng in|"
            r"MBA in|MArch in|LLM in|PhD in|Doctor of|Diploma in|Speciality Diploma in)"
            r"\s*[^|,]{3,140}",
            doc.page_content,
            re.DOTALL,
        ):
            cand = re.sub(r"^\s*\|", "", m.group(0)).strip()
            dm = re.search(
                r"(?i)\b(?:Bachelor of|Bachelor in|Master of|Master in|MSc in|MEng in|"
                r"MBA in|MArch in|LLM in|PhD in|Doctor of|Diploma in|Speciality Diploma in)",
                cand,
            )
            if dm:
                cand = cand[dm.start():]
            cand = re.split(r"\s*[|]\s*", cand)[0]
            cand = re.split(r",|\s+Concentration", cand)[0]
            cand = re.split(r"\n\s*[-•]", cand)[0]
            cand = re.sub(
                r"\s+(?:CST|CZB|CLN|CLS|CIS|CSH|CSM|CFDSS|Please select|File-based|"
                r"oral exam|Baccalaureate)", "", cand)
            cand = re.sub(r"\s+", " ", cand).strip(" .;:")
            if cand:
                add_item(cand)

    if not out:
        return None, []
    text_out = "\n".join(out)
    srcs = sorted(used_full) if used_full else sorted(used_sources)
    if srcs:
        text_out += "\n\nSource: " + ", ".join(
            s.split("\\")[-1].split("/")[-1] for s in srcs
        )
    return text_out, srcs


def _deduplicate_docs(scored):
    """Drop exact-duplicate chunks (same source + identical content).

    Chroma can return the same chunk more than once; sending it to the LLM
    multiple times just wastes tokens and makes the model comment on the
    repetition. Different chunks from the same source are kept.
    """
    seen = set()
    unique = []
    for doc, score in scored:
        key = (doc.metadata.get("source", ""), doc.page_content.strip())
        if key in seen:
            continue
        seen.add(key)
        unique.append((doc, score))
    return unique


class RAG:
    def __init__(self) -> None:
        embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)
        self.store = Chroma(
            collection_name="university_fees",
            embedding_function=embeddings,
            persist_directory=str(config.CHROMA_DIR),
        )
        self.llm = build_llm()
        # Validate: ensure the vector store is not empty.
        try:
            count = self.store._collection.count()
            if count == 0:
                print(
                    "WARNING: The vector store is empty. "
                    "Run 'python build_db.py' and 'python embed_db.py' to populate it.",
                    file=sys.stderr,
                )
        except Exception:
            pass
        self.prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
        )
        self.list_prompt = ChatPromptTemplate.from_messages(
            [("system", LIST_SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
        )
        self.compare_prompt = ChatPromptTemplate.from_messages(
            [("system", COMPARISON_SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
        )

    def retrieve(
        self, question: str, k: int | None = None, topic: str = "general",
        level: str | None = None, unis: list[str] | None = None,
    ) -> list:
        k = k or config.RETRIEVER_K
        if unis is None:
            uni = detect_university(question)
            unis = [uni] if uni else []
        else:
            uni = unis[0] if len(unis) == 1 else None
        if not unis:
            filt = None
        elif len(unis) == 1:
            filt = {"university": unis[0]}
        else:
            filt = {"university": {"$in": unis}}
        tokens = _match_tokens(question)
        pool = self.store.similarity_search_with_score(question, k=k * 10 + 10, filter=filt)
        scored = sorted(
            (
                (doc, score - _token_boost(doc.page_content, tokens)
                 - _topic_boost(doc, topic, level))
                for doc, score in pool
            ),
            key=lambda item: item[1],
        )
        hits = _deduplicate_docs(scored)[:k]
        return hits, uni

    def _deterministic_comparison(
        self, question: str, unis: list[str], level: str | None, tokens: list[str],
    ) -> tuple[str, list[str]] | None:
        """Side-by-side program comparison built straight from each university's
        catalog chunks. qwen3 cannot stop narrating comparisons, so list each
        side deterministically; the "differences" are read off the juxtaposition.
        Returns None when no side yields enough programs (caller uses the LLM).
        """
        sections: list[str] = []
        labels: list[str] = []
        sides_with_programs = 0
        phrase = _comparison_program_phrase(question)
        for u in unis:
            name = config.UNIVERSITY_NAMES.get(u, u)
            res = self.store.get(where={"$and": [
                {"university": u}, {"doc_type": "catalog"},
            ]})
            docs = [
                Document(page_content=t, metadata=m)
                for t, m in zip(res["documents"], res["metadatas"])
            ]
            det, srcs = _extract_programs_deterministic(docs, tokens, level, question, phrase)
            if det and srcs:
                body = re.sub(r"\n\nSource: .*$", "", det)
                sections.append(f"**{name} ({u})**\n{body}")
                labels += [f"{u} (catalog) - {s}" for s in srcs]
                sides_with_programs += 1
            else:
                sections.append(
                    f"**{name} ({u})**\n• No matching programs found in the available sources."
                )
        if sides_with_programs == 0:
            return None
        head = "Program comparison:"
        text_out = head + "\n\n" + "\n\n".join(sections)
        if labels:
            text_out += "\n\nSource: " + ", ".join(
                s.split("\\")[-1].split("/")[-1] for s in sorted(set(labels))
            )
        return text_out, sorted(set(labels))

    def _offer_yes_no(self, question: str, uni: str) -> tuple[str, list[str]] | None:
        """Deterministic YES/NO for "Does <uni> offer <program>?" questions.

        qwen3 narrates through these and has been caught saying NO when the
        program IS in the catalog (Q5/Q9), so the answer is read straight from
        the university's catalog/tuition chunks: normalize the asked program and
        substring-match it against the stored text. Returns (answer, sources) or
        None when the question is not this shape.
        """
        phrase = _offer_yes_no_question(question)
        if phrase is None or uni is None:
            return None
        p = _norm_offer(phrase)
        if not p:
            return None
        res = self.store.get(where={"$and": [
            {"university": uni}, {"doc_type": {"$in": ["catalog", "tuition"]}},
        ]})
        docs = [
            Document(page_content=t, metadata=m)
            for t, m in zip(res["documents"], res["metadatas"])
        ]
        matches = []  # (evidence, source, level_label)
        for d in docs:
            low = d.page_content.lower()
            norm_low = _norm_offer(low)
            matched = False
            # Try substring match first (fast, exact).
            if p in norm_low:
                matched = True
            else:
                # Line-level match: all distinctive tokens of the program must
                # appear in the SAME line of the document. This avoids false
                # positives where "phd" comes from PharmD and "mechanical"
                # from an unrelated row in the same chunk.
                p_toks = set(re.findall(r"[a-z0-9]{3,}", p))
                if p_toks:
                    for line in d.page_content.splitlines():
                        line_norm = _norm_offer(line.lower())
                        line_toks = set(re.findall(r"[a-z0-9]{3,}", line_norm))
                        if p_toks <= line_toks:
                            matched = True
                            break
            if not matched:
                continue
            lvl = _resolve_level(d.metadata, d.page_content)
            label = (
                "undergraduate" if lvl == "undergraduate"
                else "graduate" if lvl == "graduate" else None
            )
            matches.append((None, d.metadata.get("source", ""), label))
        if not matches:
            return (
                f"No — I couldn't find \"{phrase}\" listed among "
                f"{config.UNIVERSITY_NAMES[uni]}'s programs in the available "
                f"official sources.",
                [],
            )
        levels = sorted({l for _e, _s, l in matches if l})
        qual = f" ({' and '.join(levels)})" if levels else ""
        srcs = sorted({
            f"{uni} ({d.metadata['doc_type']}) - {d.metadata['source']}"
            for d in docs if p in _norm_offer(d.page_content.lower())
        })
        answer = (
            f"Yes, {config.UNIVERSITY_NAMES[uni]} offers {phrase}{qual}."
            f"\nSource: {', '.join(s.split('\\')[-1].split('/')[-1] for s in sorted(set(srcs)))}"
        )
        return answer, srcs

    def _liu_admission(
        self, question: str, level: str | None,
    ) -> tuple[str, list[str]] | None:
        """Deterministic reader for LIU's Admission-LIU.pdf bulleted table.

        The PDF is a two-page, four-column bulleted table; extraction mangles
        it: the logical columns are spread across adjacent physical cells,
        bullets wrap across lines, and the 4 Chroma chunks overlap by one or
        two rows at their boundaries. We rebuild each logical column stream
        (bullet-start cell + continuation cells), split on the bullet marker,
        and de-hyphenate the fragments. Kills the last three LLM-path calls:
        Q39 (undergraduate -> Freshman list), Q40 (graduate -> Masters list),
        Q43 (general, "Freshman" -> Freshman list).
        """
        q = question.lower()
        res = self.store.get(where={"$and": [
            {"university": "LIU"}, {"doc_type": "admission"},
        ]})
        # Reassemble the table rows chunk by chunk, skipping each chunk's
        # leading rows that duplicate the tail of the previous chunk (chunks
        # 0/1 overlap by 1 row, chunks 2/3 by 2 rows).
        merged: list[str] = []
        for t, m in zip(res["documents"], res["metadatas"]):
            if "Admission-LIU" not in m.get("source", ""):
                continue
            chunk: list[str] = []
            for line in t.splitlines():
                line = line.rstrip()
                if not line.startswith("|"):
                    continue
                if line.startswith("| ---"):
                    continue
                if re.match(r"^\|\s*LEBANESE", line, re.IGNORECASE):
                    continue
                chunk.append(line)
            n = 0
            for k in range(min(len(chunk), len(merged), 6), 0, -1):
                if merged[-k:] == chunk[:k]:
                    n = k
                    break
            merged.extend(chunk[n:])

        def cells(row: str) -> list[str]:
            s = row.strip()
            if s.startswith("|"):
                s = s[1:]
            if s.endswith("|"):
                s = s[:-1]
            return [c.strip() for c in s.split("|")]

        # Everything before the header row holding both "Masters Students" and
        # "Freshman Students" belongs to the first table (Transfer/Regular);
        # from that header on is the second table (Masters/Freshman).
        idx_b: int | None = None
        for i, row in enumerate(merged):
            c = cells(row)
            if any(x == "Masters Students" for x in c) and \
                    any(x == "Freshman Students" for x in c):
                idx_b = i - 2
                break
        seg_a = merged[:idx_b] if idx_b else merged
        seg_b = merged[idx_b:] if idx_b else []

        transfer: list[str] = []
        regular: list[str] = []
        for row in seg_a:
            c = cells(row)
            if len(c) >= 4:
                transfer += [c[0], c[1]]  # Transfer = cols 0+1
                regular.append(c[3])      # Regular  = col 3
        masters: list[str] = []
        freshman: list[str] = []
        for row in seg_b:
            c = cells(row)
            if len(c) >= 1:
                masters.append(c[0])      # Masters  = col 0
            if len(c) >= 2:
                freshman.append(c[1])     # Freshman = col 1

        def stream_items(seq: list[str]) -> list[str]:
            items: list[str] = []
            cur: str | None = None
            for cell in seq:
                cell = cell.replace("A\xa0", "\u00b7").strip()
                if not cell:
                    continue
                if cell == "Degree":      # stray fragment of the Baccalaureate
                    continue              # Degree wrap in the Masters column
                if cell.startswith("\u00b7") or cell.startswith("-"):
                    if cur is not None:
                        items.append(cur)
                    cur = re.sub(r"^[\u00b7\-]\s*", "", cell).strip()
                else:
                    if cur is None:
                        continue
                    cur = cur + " " + cell
            if cur is not None:
                items.append(cur)
            return items

        def clean(text: str) -> str:
            t = " ".join(text.split())
            t = re.sub(r"\bBaccalaureateDegree\s*\(BACC\b",
                       "Baccalaureate Degree (BACC", t)
            t = re.sub(r"\bBaccalaureateDegree", "Baccalaureate Degree", t)
            t = re.sub(r"\bIl\)or\b|\blIl\)or\b", "II) or", t)
            t = re.sub(r"\blIl\)", "II)", t)
            t = re.sub(r"\bdegree\(BT3\)\s*or\b", "degree (BT3) or", t)
            t = re.sub(r"\bdegree\(BT3\)", "degree (BT3)", t)
            t = re.sub(r"\bequiva-\s*lence\b", "equivalence", t)
            t = re.sub(r"\bsecu-\s*rity\b", "security", t)
            t = re.sub(r"\bapplica-\s*tion\b", "application", t)
            t = re.sub(r"\bsubmittheir\b", "submit their", t)
            t = re.sub(r"\b10-11-\s*and\s*12\b", "10-11-12", t)
            t = re.sub(r"LL>lol|LL>lEnglishEntranceExam"
                       r"|LL>iol\s+English\s+Entrance\s+Exam", "", t)
            t = re.sub(r"\(EEE\)\s*J>\s*20", "", t)
            t = re.sub(r"(\d)\s+\$", r"\1$", t)
            t = re.sub(r"\s+", " ", t).strip()
            return t.rstrip(" .;,")

        def drop_prefixes(items: list[str]) -> list[str]:
            keep: list[str] = []
            for it in items:
                if any(it != o and o.startswith(it) for o in items):
                    continue
                if it not in keep:
                    keep.append(it)
            return keep

        groups: dict[str, list[str]] = {
            "Transfer Students": drop_prefixes(
                [clean(i) for i in stream_items(transfer)]),
            "Regular Students": drop_prefixes(
                [clean(i) for i in stream_items(regular)]),
            "Masters Students": drop_prefixes(
                [clean(i) for i in stream_items(masters)]),
        }
        fr = [clean(i) for i in stream_items(freshman)]
        # The bullet marker for "Copy of SAT I and SAT II ..." is mangled into
        # the garbage "(EEE) J> 20·" cell, so the two bullets merge; split them
        # back apart.
        fixed: list[str] = []
        for it in fr:
            if " exam (EEE) Copy of SAT I" in it:
                a, b = it.split(" exam (EEE) Copy of SAT I", 1)
                fixed.append(a + " exam (EEE)")
                fixed.append("Copy of SAT I" + b)
            else:
                fixed.append(it)
        groups["Freshman Students"] = drop_prefixes(fixed)

        if "transfer" in q:
            wanted = ["Transfer Students"]
        elif "regular" in q:
            wanted = ["Regular Students"]
        elif level == "graduate" or re.search(r"\bgraduates?\b|\bmasters?\b", q):
            wanted = ["Masters Students"]
        elif level == "undergraduate" or "undergrad" in q or "freshman" in q:
            wanted = ["Freshman Students"]
        else:
            wanted = list(groups.keys())

        kind = ("required documents" if "document" in q
                else "admission requirements")
        lvl = {"undergraduate": "undergraduate",
               "graduate": "graduate"}.get(level, "")
        lvl_txt = f" for {lvl} studies" if lvl else ""
        out = [f"{config.UNIVERSITY_NAMES['LIU']} {kind}{lvl_txt}:"]
        for h in wanted:
            items = [i for i in groups[h] if i]
            if items:
                out.append(f"**{h}**")
                out.extend(f"- {i}" for i in items)
        srcs = sorted({f"LIU (admission) - {m.get('source', 'Admission-LIU.pdf')}"
                       for m in res["metadatas"]
                       if "Admission-LIU" in m.get("source", "")})
        text_out = "\n".join(out)
        text_out += "\n\nSource: " + ", ".join(
            s.split("\\")[-1].split("/")[-1] for s in srcs
        )
        return text_out, srcs

    def _bou_admission(
        self, question: str, level: str | None,
    ) -> tuple[str, list[str]] | None:
        """Extract UOB admission requirements from its SharePoint-derived docs.

        UOB's admission pages render section titles as bare <strong> lines
        ("Admissions Examinations", "Deadlines for Applications") rather than
        "admission requirements" headings, so the generic heading->bullet walker
        finds nothing. This reader groups the - bullets (and paragraphs, for the
        paragraph-only graduate page) under each section heading of the matching
        level doc and returns the requirement/documents bullets, or the
        English-proficiency section for proficiency questions.

        The stored chunks can split a heading from its body across chunk
        boundaries, so the chunks of each source are joined (in store order,
        stripping the embedding context prefix) and parsed as one markdown doc.
        """
        q = question.lower()
        want_english = bool(re.search(r"\benglish\b", q)) or "proficien" in q
        want_documents = bool(re.search(r"\bdocument", q))
        want_deadlines = bool(re.search(r"\bdeadline", q))

        res = self.store.get(where={"$and": [
            {"university": "BOU"}, {"doc_type": "admission"},
        ]})
        chunks = [
            (m.get("source", ""), _resolve_level(m, t), t)
            for t, m in zip(res["documents"], res["metadatas"])
        ]
        if level:
            exact = [c for c in chunks if c[1] == level]
            chunks = exact if exact else [c for c in chunks if c[1] is None]
        if not chunks:
            return None

        # Rebuild one markdown text per source (chunks are stored in order).
        by_src: list[tuple[str, list[str]]] = []
        for src, _lvl, text in chunks:
            body = text.split("\n\n", 1)[1] if "\n\n" in text else text
            if by_src and by_src[-1][0] == src:
                by_src[-1][1].append(body)
            else:
                by_src.append((src, [body]))
        docs = [("\n".join(parts), src) for src, parts in by_src]

        sections: list[tuple[str, list[str], list[str], str]] = []  # heading, bullets, paras, src
        for doc_text, src in docs:
            heading: str | None = None
            bullets: list[str] = []
            paras: list[str] = []
            for line in doc_text.splitlines():
                m = re.match(r"^\s{0,3}(#{1,6})\s*(.*)$", line)
                if m:
                    if heading is not None and (bullets or paras):
                        sections.append((heading, bullets, paras, src))
                    heading = m.group(2).strip()
                    bullets, paras = [], []
                elif heading is not None and re.match(r"^\s*[-•]\s+", line):
                    bullets.append(re.sub(r"^\s*[-•]\s+", "", line).strip())
                elif heading is not None:
                    t = line.strip()
                    if t and not t.startswith("| ") and not t.startswith("Source:"):
                        paras.append(t)
            if heading is not None and (bullets or paras):
                sections.append((heading, bullets, paras, src))

        if not sections:
            return None

        skip_h = ("entrance and language exam dates",
                  "registration", "early admission", "readmission for undergraduates")
        if want_english:
            pref = [s for s in sections if "proficien" in s[0].lower()]
            wanted = pref if pref else [
                s for s in sections if "language" in s[0].lower()
            ]
        elif want_deadlines:
            wanted = [s for s in sections if "deadline" in s[0].lower()]
        else:
            bullet_sections = [
                s for s in sections if s[1] and s[0].lower() not in skip_h
            ]
            if bullet_sections:
                wanted = bullet_sections
            else:
                wanted = [
                    s for s in sections
                    if s[0].lower() not in skip_h
                    and s[0].lower() not in ("undergraduate admissions",
                                             "graduate admissions")
                ]
        if not wanted:
            return None

        kind = ("English proficiency" if want_english
                else "required documents" if want_documents
                else "application deadlines" if want_deadlines
                else "admission requirements")
        lvl = {"undergraduate": "undergraduate", "graduate": "graduate"}.get(level, "")
        lvl_txt = f" for {lvl} studies" if lvl else ""
        out = [f"{config.UNIVERSITY_NAMES['BOU']} {kind}{lvl_txt}:"]
        srcs: set[str] = set()
        for h, bullets, paras, src in wanted:
            if src:
                srcs.add(f"BOU (admission) - {src}")
            out.append(f"**{h}**")
            if bullets:
                out.extend(f"- {b}" for b in bullets)
            elif paras:
                out.extend(f"- {p}" for p in paras[:6])
        text_out = "\n".join(out)
        if srcs:
            text_out += "\n\nSource: " + ", ".join(
                s.split("\\")[-1].split("/")[-1] for s in sorted(srcs)
            )
        return text_out, sorted(srcs)

    def _deterministic_admission(
        self, question: str, uni: str, level: str | None,
    ) -> tuple[str, list[str]] | None:
        """Extract admission requirement bullets straight from the stored text.

        qwen3 narrates through admission questions and has been caught saying
        "I couldn't find this information" when the requirement list IS present
        (LAU undergraduate, Q41/Q46), so the bullets are read off the markdown
        sections instead. Returns (answer, sources) or None when the known
        section layout does not apply (caller keeps the LLM path).
        """
        q = question.lower()
        want_english = bool(re.search(r"\benglish\b", q)) or "proficien" in q
        want_documents = bool(re.search(r"\bdocument", q))
        want_deadlines = bool(re.search(r"\bdeadline", q))

        # A university with no admission content at all (no admission chunks and
        # no admission-requirement headings anywhere) is answered "couldn't
        # find" deterministically instead of letting qwen3 narrate its search
        # (BOU Q45). Universities whose admission text lives in catalog chunks
        # (USJ) or mangled PDF tables (LIU) are NOT short-circuited here.
        all_docs = self.store.get(where={"university": uni})
        has_admission_content = any(
            (m.get("doc_type") == "admission")
            for m in all_docs["metadatas"]
        ) or any(
            p in d.lower()
            for d in all_docs["documents"]
            for p in ("admission requirements", "admissions requirements",
                      "required documents", "general admission")
        )
        if not has_admission_content:
            return (
                f"I couldn't find admission requirements for "
                f"{config.UNIVERSITY_NAMES[uni]} in the available official sources.",
                [],
            )

        # LIU's admission content is a mangled four-column bulleted PDF table
        # that the generic heading->bullet walker cannot parse (the "columns"
        # are not markdown headings and bullets wrap across cell boundaries).
        if uni == "LIU":
            return self._liu_admission(question, level)
        # UOB's admission pages use bare <strong> section titles instead of
        # "admission requirements" headings, so they get their own reader.
        if uni == "BOU":
            return self._bou_admission(question, level)

        res = self.store.get(where={"$and": [
            {"university": uni}, {"doc_type": "admission"},
        ]})
        docs = [
            Document(page_content=t, metadata=m)
            for t, m in zip(res["documents"], res["metadatas"])
        ]
        # BAU graduate admission text lives in its graduate catalog, not in an
        # admission chunk (Q44).
        if uni == "BAU" and level == "graduate":
            res = self.store.get(where={"$and": [
                {"university": uni}, {"doc_type": "catalog"},
            ]})
            docs += [
                Document(page_content=t, metadata=m)
                for t, m in zip(res["documents"], res["metadatas"])
                if "admissions requirements" in t.lower()
            ]

        resolved = [
            (d, _resolve_level(d.metadata, d.page_content)) for d in docs
        ]
        if level:
            exact = [d for d, r in resolved if r == level]
            pool = exact if exact else [d for d, r in resolved if r is None]
        else:
            pool = [d for d, _ in resolved]
        if not pool:
            return None

        def heading_match(text: str) -> bool:
            t = text.strip("# ").lower()
            if want_english:
                return ("english" in t
                        and ("proficien" in t or "proficiency" in t or "language" in t))
            if want_documents:
                return "document" in t
            if want_deadlines:
                return "deadline" in t
            return (bool(re.search(r"\b(?:general\s+)?admissions?\s+requirements?\b", t))
                    or "application requirements for graduate programs" in t)

        sections: list[tuple[str, list[str], str]] = []
        for doc in pool:
            cur: str | None = None
            buf: list[str] = []
            para_buf: list[str] = []  # non-bullet paragraphs under heading
            src = doc.metadata.get("source", "")
            for line in doc.page_content.splitlines():
                m = re.match(r"^\s{0,3}(#{1,6})\s*(.*)$", line)
                if m:
                    if cur and buf:
                        sections.append((cur, buf, src))
                    elif cur and para_buf:
                        # Deadline sections may have paragraphs, not bullets
                        sections.append((cur, para_buf, src))
                    body = m.group(2).strip()
                    cur = body if heading_match(body) else None
                    buf = []
                    para_buf = []
                elif cur is not None:
                    stripped = line.strip()
                    if re.match(r"^\s*[-•]\s+", line):
                        buf.append(re.sub(r"^\s*[-•]\s+", "", line).strip())
                    elif stripped and not stripped.startswith("|") and not stripped.startswith("Source:"):
                        para_buf.append(stripped)
            if cur and buf:
                sections.append((cur, buf, src))
            elif cur and para_buf:
                sections.append((cur, para_buf, src))
        # For deadline queries: if no section matched, scan all chunks for
        # deadline-related bullets (e.g. "Deadline: ...", "Submission: ...").
        if want_deadlines and not sections:
            for doc in pool:
                src = doc.metadata.get("source", "")
                for line in doc.page_content.splitlines():
                    stripped = line.strip()
                    if re.match(r"^\s*[-•]\s+", stripped):
                        bullet = re.sub(r"^\s*[-•]\s+", "", stripped).strip()
                        if re.search(r"deadline|submission|exam\s+date", bullet, re.IGNORECASE):
                            sections.append(("Application Deadlines", [bullet], src))
            # Dedupe bullets
            if sections:
                seen = set()
                deduped = []
                for h, bullets, s in sections:
                    new_bullets = [b for b in bullets if b not in seen]
                    for b in new_bullets:
                        seen.add(b)
                    if new_bullets:
                        deduped.append((h, new_bullets, s))
                sections = deduped

        if not sections:
            return None
        # Dedupe sections by heading, merging bullets from repeated headings
        # (BAU lists "Required Documents" for both Sophomore and Freshman).
        merged: dict[str, list[str]] = {}
        srcs: set[str] = set()
        for heading, bullets, src in sections:
            key = heading.strip("# ").strip()
            merged.setdefault(key, [])
            for b in bullets:
                if b not in merged[key]:
                    merged[key].append(b)
            if src:
                srcs.add(f"{uni} (admission) - {src}")

        kind = "English proficiency" if want_english else (
            "required documents" if want_documents else (
                "application deadlines" if want_deadlines else "admission requirements"
            )
        )
        lvl = {"undergraduate": "undergraduate", "graduate": "graduate"}.get(level, "")
        lvl_txt = f" for {lvl} studies" if lvl else ""
        head = (
            f"{config.UNIVERSITY_NAMES[uni]} {kind}{lvl_txt}:"
        )
        out = [head]
        for heading, bullets in merged.items():
            out.append(f"**{heading}**")
            out.extend(f"- {b}" for b in bullets)
        text_out = "\n".join(out)
        if srcs:
            text_out += "\n\nSource: " + ", ".join(
                s.split("\\")[-1].split("/")[-1] for s in sorted(srcs)
            )
        return text_out, sorted(srcs)

    def _deterministic_scholarship(
        self, question: str, hits: list, uni: str | None,
    ) -> str | None:
        """Extract scholarship/financial-aid bullets from retrieved chunks.

        Returns a clean bullet list or None when no relevant content is found.
        """
        if not uni:
            return None
        _SCHOL_KW = re.compile(
            r"scholarship|financial aid|grant|merit|need.based|discount|"
            r"award|loan|assistantship", re.IGNORECASE,
        )
        _META_RE = re.compile(
            r"^university\s*:|^document type\s*:|^level\s*:", re.IGNORECASE,
        )
        lines_out: list[str] = []
        seen: set[str] = set()
        for doc, _score in hits:
            if doc.metadata.get("university") != uni:
                continue
            for line in doc.page_content.splitlines():
                stripped = line.strip().lstrip("-•* ").strip()
                if not stripped or len(stripped) < 10:
                    continue
                if _META_RE.match(stripped):
                    continue
                if stripped.startswith("|"):
                    continue
                if not _SCHOL_KW.search(stripped):
                    continue
                key = stripped.lower()
                if key in seen:
                    continue
                seen.add(key)
                lines_out.append(f"- {stripped}")
        if not lines_out:
            return None
        lines_out = lines_out[:12]
        return f"**{uni} — Scholarships & Financial Aid**\n\n" + "\n".join(lines_out)

    def _deterministic_tuition_comparison(
        self, question: str, unis: list[str], level: str | None,
    ) -> tuple[str, list[str]] | None:
        """Side-by-side per-credit tuition across universities.

        Feeds the same per-university deterministic fee readers with each
        university's own tuition chunks, so "compare tuition at BAU, BOU, LIU,
        USJ" cannot collapse into one university (Q30) and "which is lowest"
        (Q38) is read off the numbers.
        """
        level = level or "undergraduate"
        rows = []  # (uni, name, body, min_usd, pretty_src)
        for u in unis:
            res = self.store.get(where={"$and": [
                {"university": u}, {"doc_type": "tuition"},
            ]})
            docs = [
                Document(page_content=t, metadata=m)
                for t, m in zip(res["documents"], res["metadatas"])
            ]
            ans = _deterministic_tuition(question, docs, u, level)
            if not ans:
                continue
            body = ans.split("\nSource:", 1)[0].strip()
            vals = [int(v.replace(",", "")) for v in re.findall(r"\$([\d,]+)", ans)]
            pretty = ans.split("\nSource:", 1)[1].strip().rstrip(".") if "\nSource:" in ans else ""
            rows.append((
                u, config.UNIVERSITY_NAMES.get(u, u), body,
                min(vals) if vals else None, pretty,
            ))
        if len(rows) < 2:
            return None
        text = "Per-credit tuition comparison:\n" + "\n".join(
            f"- **{name}**: {body}" for _u, name, body, _v, _p in rows
        )
        q_low = question.lower()
        if any(w in q_low for w in (
            "lower", "lowest", "cheaper", "cheapest", "least", "minimum", "min"
        )):
            best = min(rows, key=lambda r: r[3] if r[3] is not None else 10 ** 9)
            if best[3] is not None:
                word = ("cheaper" if "cheaper" in q_low else
                        "lower" if "lower" in q_low else "lowest")
                text += (f"\n\n{best[1]} has the {word} rate at "
                         f"${best[3]} per credit.")
        srcs = [f"{u} (tuition) - {p}" for u, _n, _b, _v, p in rows if p]
        text += "\n\nSource: " + ", ".join(dict.fromkeys(p for _u, _n, _b, _v, p in rows if p))
        return text, srcs

    def _deterministic_level_tuition(
        self, question: str, uni: str,
    ) -> tuple[str, list[str]] | None:
        """Undergraduate vs graduate fee for "difference between the levels".

        Re-runs the deterministic fee readers once per level and juxtaposes the
        two figures, so "difference between BAU undergraduate and graduate
        Engineering tuition" (Q35) shows both sides instead of the graduate
        range alone.
        """
        res = self.store.get(where={"$and": [
            {"university": uni}, {"doc_type": "tuition"},
        ]})
        docs = [
            Document(page_content=t, metadata=m)
            for t, m in zip(res["documents"], res["metadatas"])
        ]
        sides = []  # (body, pretty_src)
        for lvl in ("undergraduate", "graduate"):
            ans = _deterministic_tuition(question, docs, uni, lvl)
            if ans:
                body = ans.split("\nSource:", 1)[0].strip()
                pretty = ans.split("\nSource:", 1)[1].strip().rstrip(".") if "\nSource:" in ans else ""
                sides.append((body, pretty))
        if len(sides) < 2:
            return None
        text = "Difference between levels:\n" + "\n".join(
            f"- **{label}**: {body}"
            for (body, _p), label in zip(sides, ("Undergraduate", "Graduate"))
        )
        srcs = [f"{uni} (tuition) - {p}" for _b, p in sides if p]
        text += "\n\nSource: " + ", ".join(dict.fromkeys(p for _b, p in sides if p))
        return text, srcs

    def answer(self, question: str) -> dict:
        reply = casual_reply(question)
        if reply is not None:
            return {"answer": reply, "sources": [], "university": None, "hits": []}
        question = expand_abbreviations(question)
        question = question.strip().rstrip("/\\,;:!?.")
        topic = detect_topic(question)
        level = detect_level(question)
        if topic == "salary":
            # Salary / employment-outcome data is not published in any indexed
            # document. Answer that directly instead of dumping unrelated
            # catalog content (e.g. graduate program lists).
            uni = detect_university(question)
            if uni:
                ans = (
                    f"I couldn't find official information about salaries or employment "
                    f"outcomes for {config.UNIVERSITY_NAMES[uni]} graduates in the "
                    f"available university sources."
                )
            else:
                ans = (
                    "I couldn't find official salary or employment information in the "
                    "available university sources."
                )
            return {"answer": ans, "sources": [], "university": uni, "hits": []}
        # Future-year tuition questions: the indexed data covers 2025-2027.
        # Detect questions asking for a year beyond that and answer honestly.
        _year_match = re.search(r"\b(20[3-9]\d)\b", question)
        if _year_match and topic == "tuition":
            asked_year = int(_year_match.group(1))
            if asked_year > 2027:
                uni = detect_university(question)
                name = config.UNIVERSITY_NAMES[uni] if uni else "the university"
                ans = (
                    f"The official sources provide tuition data for 2025-2027 only. "
                    f"I don't have an official fee for {asked_year} at {name}."
                )
                return {"answer": ans, "sources": [], "university": uni, "hits": []}
        if topic == "general" and any(
            w in re.sub(r"[^a-z\s]", " ", question.lower()) for w in FACT_WORDS
        ):
            # Statistics (acceptance rates, rankings, student numbers, reputation)
            # are never published in the indexed documents; say so directly
            # instead of letting qwen3 narrate through the empty search.
            uni = detect_university(question)
            if uni:
                ans = (
                    f"I couldn't find official statistics (such as acceptance rates, "
                    f"rankings, or student numbers) for {config.UNIVERSITY_NAMES[uni]} "
                    f"in the available university sources."
                )
            else:
                ans = (
                    "I couldn't find official statistics (such as acceptance rates, "
                    "rankings, or student numbers) in the available university sources."
                )
                return {"answer": ans, "sources": [], "university": uni, "hits": []}
        # "Cheapest university for X" with no specific unis named: compare all 5.
        q_low_check = question.lower()
        _CHEAP_TRIGGERS = ("cheapest", "lowest", "least expensive", "most affordable")
        if (topic == "tuition"
                and any(t in q_low_check for t in _CHEAP_TRIGGERS)
                and not _detect_universities(question)):
            comp = self._deterministic_tuition_comparison(
                question, list(config.UNIVERSITY_ALIASES.keys()), level,
            )
            if comp:
                return {"answer": comp[0], "sources": comp[1],
                        "university": None, "hits": []}
        comparison = _is_comparison(question)
        unis = _detect_universities(question) if comparison else None
        # Program comparisons ("Compare Computer Engineering at BOU and LIU.")
        # can classify as "general" because the question names no program word
        # (undergraduate/graduate/program/...). Route them through the
        # deterministic comparison when program tokens are present.
        if comparison and len(unis) >= 2 and (
            topic == "programs"
            or (topic == "general" and bool(_match_tokens(question)))
        ):
            comp = self._deterministic_comparison(
                question, unis, level, _match_tokens(question)
            )
            if comp:
                return {"answer": comp[0], "sources": comp[1], "university": None, "hits": []}
        if topic == "admission" and not comparison:
            # Admission requirements are answered deterministically from the
            # stored admission sections; qwen3 narrates through them and has
            # reported "couldn't find" when the list IS present (LAU UG, Q41/Q46).
            uni_single = detect_university(question)
            if uni_single:
                adm = self._deterministic_admission(question, uni_single, level)
                if adm:
                    return {"answer": adm[0], "sources": adm[1],
                            "university": uni_single, "hits": []}
        elif topic == "general" and not comparison:
            # "What documents are required for LIU Freshman students?" (Q43)
            # classifies as general (no admission/program vocabulary) but is a
            # document-requirements question, so route it to the same
            # deterministic admission reader.
            ql = question.lower()
            if ("documents" in ql and "required" in ql) or "admission" in ql:
                uni_single = detect_university(question)
                if uni_single:
                    adm = self._deterministic_admission(question, uni_single, level)
                    if adm:
                        return {"answer": adm[0], "sources": adm[1],
                                "university": uni_single, "hits": []}
        if topic == "programs" and not comparison:
            # "Does <uni> offer <program>?" is answered YES/NO straight from the
            # university's stored text; qwen3 has been caught answering NO when
            # the program is listed (Q5/Q9).
            uni_single = detect_university(question)
            offer = self._offer_yes_no(question, uni_single)
            if offer:
                # Multi-part: "Does X offer Y, and what is the tuition?"
                # When the answer is NO, also try to answer the tuition part.
                q_low = question.lower()
                has_tuition_part = bool(re.search(
                    r"\band\b.{0,20}\b(tuition|fee|cost|how much|per credit)\b",
                    q_low,
                ))
                answer_text = offer[0]
                srcs = list(offer[1])
                if (has_tuition_part and answer_text.lower().startswith("no")
                        and uni_single):
                    t_res = self.store.get(where={"$and": [
                        {"university": uni_single}, {"doc_type": "tuition"},
                    ]})
                    t_docs = [
                        Document(page_content=t, metadata=m)
                        for t, m in zip(t_res["documents"], t_res["metadatas"])
                    ]
                    t_ans = _deterministic_tuition(question, t_docs, uni_single, level)
                    if t_ans:
                        t_body = t_ans.split("\nSource:", 1)[0].strip()
                        t_src = t_ans.split("\nSource:", 1)[1].strip() if "\nSource:" in t_ans else ""
                        answer_text += f"\n\n{t_body}"
                        if t_src:
                            srcs.append(f"{uni_single} (tuition) - {t_src}")
                return {"answer": answer_text, "sources": srcs,
                        "university": uni_single, "hits": []}
            # Generic degree-type question: "Does X offer a PhD/Master's?"
            # When _offer_yes_no returns None (phrase too short), search the
            # catalog for any programs of the asked degree type.
            _DEG_TYPE_RE = re.search(
                r"(?i)\b(phd|ph\.d|master'?s?|bachelor'?s?)\b",
                question,
            )
            if _DEG_TYPE_RE and uni_single:
                deg = _DEG_TYPE_RE.group(1).lower()
                deg_key = "phd" if "phd" in deg or "ph.d" in deg else (
                    "master" if "master" in deg else "bachelor"
                )
                deg_label = {"phd": "PhD", "master": "Master's", "bachelor": "Bachelor's"}[deg_key]
                res = self.store.get(where={"$and": [
                    {"university": uni_single}, {"doc_type": "catalog"},
                ]})
                found_programs = []
                for t, m in zip(res["documents"], res["metadatas"]):
                    for line in t.splitlines():
                        low = line.lower()
                        if deg_key in low and ("|" in line or "###" in line):
                            prog_name = line.lstrip("#|* -").strip()
                            if len(prog_name) > 5:
                                found_programs.append(prog_name)
                if found_programs:
                    progs = ", ".join(sorted(set(found_programs))[:5])
                    return {
                        "answer": f"Yes, {config.UNIVERSITY_NAMES[uni_single]} offers {deg_label} programs, including: {progs}.",
                        "sources": [f"{uni_single} (catalog)"],
                        "university": uni_single,
                        "hits": [],
                    }
                else:
                    return {
                        "answer": f"No — I couldn't find {deg_label} programs listed among {config.UNIVERSITY_NAMES[uni_single]}'s offerings in the available official sources.",
                        "sources": [],
                        "university": uni_single,
                        "hits": [],
                    }
        if comparison and topic == "tuition" and len(unis) >= 2:
            comp = self._deterministic_tuition_comparison(question, unis, level)
            if comp:
                return {"answer": comp[0], "sources": comp[1], "university": None, "hits": []}
        if topic == "tuition" and re.search(
            r"\bdifference\b", question, re.IGNORECASE
        ) and re.search(
            r"undergraduate.{0,40}graduate|graduate.{0,40}undergraduate",
            question, re.IGNORECASE,
        ) and (unis is None or len(unis) == 1):
            # "difference between undergraduate and graduate Engineering
            # tuition": show both levels instead of one side.
            uni_single = detect_university(question)
            if uni_single:
                diff = self._deterministic_level_tuition(question, uni_single)
                if diff:
                    return {"answer": diff[0], "sources": diff[1],
                            "university": uni_single, "hits": []}
        # Multi-part: "Does X offer Y, and what is the tuition?" where topic
        # is tuition (not programs). Check for the "does X offer" pattern and
        # combine existence + tuition answers.
        if topic == "tuition":
            uni_single = detect_university(question)
            offer = self._offer_yes_no(question, uni_single)
            if offer:
                q_low = question.lower()
                has_tuition_part = bool(re.search(
                    r"\band\b.{0,20}\b(tuition|fee|cost|how much|per credit)\b",
                    q_low,
                ))
                answer_text = offer[0]
                srcs = list(offer[1])
                if (has_tuition_part and answer_text.lower().startswith("no")
                        and uni_single):
                    t_res = self.store.get(where={"$and": [
                        {"university": uni_single}, {"doc_type": "tuition"},
                    ]})
                    t_docs = [
                        Document(page_content=t, metadata=m)
                        for t, m in zip(t_res["documents"], t_res["metadatas"])
                    ]
                    t_ans = _deterministic_tuition(question, t_docs, uni_single, level)
                    if t_ans:
                        t_body = t_ans.split("\nSource:", 1)[0].strip()
                        t_src = t_ans.split("\nSource:", 1)[1].strip() if "\nSource:" in t_ans else ""
                        answer_text += f"\n\n{t_body}"
                        if t_src:
                            srcs.append(f"{uni_single} (tuition) - {t_src}")
                return {"answer": answer_text, "sources": srcs,
                        "university": uni_single, "hits": []}
        # For "list the programs" queries, expand the retrieval query with
        # program vocabulary so catalog chunks with actual program names rank
        # ahead of admission prose and fee tables.
        if topic == "programs":
            retr_query = question + " " + " ".join(_program_terms(level))
        else:
            retr_query = question
        if comparison and len(unis) >= 2:
            # Balance the context: retrieve each university separately and
            # interleave the hits, otherwise the bigger corpus (e.g. BAU's 91
            # chunks vs BOU's 7) floods the context and the other side is absent.
            per_uni = []
            for u in unis:
                h, _ = self.retrieve(retr_query, topic=topic, level=level, unis=[u])
                per_uni.append(h)
            hits = []
            for i in range(max(len(h) for h in per_uni)):
                for h in per_uni:
                    if i < len(h):
                        hits.append(h[i])
            uni = None
        else:
            hits, uni = self.retrieve(retr_query, topic=topic, level=level, unis=unis)
        if topic == "programs" and not comparison:
            # Prefer a deterministic list straight from the retrieved chunks:
            # fast, stable, and immune to qwen3's narration. Fall back to the
            # LLM only when the known source formats yield too few items.
            pool = [doc for doc, _ in hits]
            if uni and level:
                # Guarantee the catalog of the requested level is consulted:
                # LIU catalogs are indexed with level='both', so the retriever
                # may rank the graduate catalog ahead of the undergraduate one.
                res = self.store.get(where={"$and": [
                    {"university": uni}, {"doc_type": "catalog"},
                ]})
                seen = {(d.metadata.get("source"), d.page_content) for d in pool}
                pool += [
                    Document(page_content=t, metadata=m)
                    for t, m in zip(res["documents"], res["metadatas"])
                    if (m.get("source"), t) not in seen
                    and _resolve_level(m, t) in (None, level)
                ]
            det, det_srcs = _extract_programs_deterministic(
                pool, _match_tokens(question), level, question
            )
            # Some universities publish undergraduate program lists only as the
            # first column of their tuition-fee table (e.g. BAU has no separate
            # undergraduate catalog). When the catalog chunks yielded nothing,
            # supplement the pool with the university's undergraduate tuition
            # rows and retry before giving up on the deterministic path.
            if not det and uni and level == "undergraduate":
                res = self.store.get(where={"$and": [
                    {"university": uni}, {"doc_type": "tuition"},
                    {"level": "undergraduate"},
                ]})
                extra = [
                    Document(page_content=t, metadata=m)
                    for t, m in zip(res["documents"], res["metadatas"])
                ]
                if extra:
                    det, det_srcs = _extract_programs_deterministic(
                        pool + extra, _match_tokens(question), level, question
                    )
            # BAU's undergraduate tuition table only lists faculty-level rows
            # ("ENGINEERING") with no per-major breakdown. Instead of answering
            # with a bare header row, note the limitation and fall back to the
            # graduate catalog's engineering programs.
            if (det and uni == "BAU" and level == "undergraduate"
                    and _is_header_only_list(det)
                    and "engineering" in question.lower()):
                res = self.store.get(where={"$and": [
                    {"university": "BAU"}, {"doc_type": "catalog"},
                ]})
                grad_pool = [
                    Document(page_content=t, metadata=m)
                    for t, m in zip(res["documents"], res["metadatas"])
                ]
                grad_det, grad_srcs = _extract_programs_deterministic(
                    grad_pool, _match_tokens(question), "graduate", question
                )
                if grad_det:
                    note = (
                        "BAU's undergraduate sources list Engineering as a single "
                        "program (its tuition table does not break it down by major). "
                        "The BAU Graduate Catalog 2026-2027 lists these engineering "
                        "programs:\n\n" + grad_det
                    )
                    det, det_srcs = note, grad_srcs
                    pool = pool + grad_pool
            if det:
                meta_by_src = {d.metadata.get("source", ""): d.metadata for d in pool}
                return {
                    "answer": det,
                    "sources": [
                        f"{meta_by_src[s]['university']} ({meta_by_src[s]['doc_type']}) - {s}"
                        for s in det_srcs if s in meta_by_src
                    ],
                    "university": uni,
                    "hits": hits,
                }
        # For tuition questions the fee can be read straight from the table, so
        # the deterministic extractor answers BEFORE the LLM even runs; qwen3 is
        # used only when no exact row/rate is found.
        if topic == "tuition":
            # Scan every tuition chunk of the target university, not just the
            # top hits, so the program's row is found even when it is not the
            # best-ranked hit.
            pool = [doc for doc, _ in hits]
            if uni:
                res = self.store.get(where={"$and": [
                    {"university": uni}, {"doc_type": "tuition"},
                ]})
                seen = {(d.metadata.get("source"), d.page_content) for d in pool}
                pool += [
                    Document(page_content=t, metadata=m)
                    for t, m in zip(res["documents"], res["metadatas"])
                    if (m.get("source"), t) not in seen
                ]
            answer_text = _deterministic_tuition(question, pool, uni, level)
            if answer_text:
                return {
                    "answer": answer_text,
                    "sources": list(dict.fromkeys(
                        f"{doc.metadata['university']} ({doc.metadata['doc_type']}) - "
                        f"{doc.metadata['source']}"
                        for doc, _ in hits
                    )),
                    "university": uni,
                    "hits": hits,
                }
            # Fall through to the LLM below.
        if topic == "scholarships":
            answer_text = self._deterministic_scholarship(question, hits, uni)
            if answer_text:
                return {
                    "answer": answer_text,
                    "sources": list(dict.fromkeys(
                        f"{doc.metadata['university']} ({doc.metadata['doc_type']}) - "
                        f"{doc.metadata['source']}"
                        for doc, _ in hits
                    )),
                    "university": uni,
                    "hits": hits,
                }
        num_blocks = 8 if comparison else (5 if topic == "programs" else _dynamic_context_blocks(question, topic))
        blocks = []
        sources = []
        src_count = {}
        for doc, score in hits[:num_blocks]:
            src = doc.metadata["source"]
            # Don't flood the context with several chunks of the same document;
            # the model should answer from a variety of sources, not narrate
            # that the same PDF appeared multiple times.
            if src_count.get(src, 0) >= 2:
                continue
            src_count[src] = src_count.get(src, 0) + 1
            blocks.append(f"Source: {src}\n{doc.page_content}")
            label = f"{doc.metadata['university']} ({doc.metadata['doc_type']}) - {src}"
            if label not in sources:
                sources.append(label)
        context = "\n\n---\n\n".join(blocks)
        provider = config.LLM_PROVIDER.lower().strip()
        try:
            if comparison:
                messages = self.compare_prompt.format_messages(context=context, question=question)
                if provider == "ollama":
                    raw = self.llm.invoke(messages, options={"num_predict": 900}).content
                else:
                    raw = self.llm.invoke(messages, max_tokens=900).content
            elif topic == "programs":
                messages = self.list_prompt.format_messages(context=context, question=question)
                if provider == "ollama":
                    raw = self.llm.invoke(messages, options={"num_predict": 900}).content
                else:
                    raw = self.llm.invoke(messages, max_tokens=900).content
            else:
                messages = self.prompt.format_messages(context=context, question=question)
                raw = self.llm.invoke(messages).content
        except Exception as exc:
            return {
                "answer": f"I'm sorry — the language model is temporarily unavailable. Please try again later. ({type(exc).__name__})",
                "sources": sources,
                "university": uni,
                "hits": hits,
            }
        if topic == "programs" and not comparison:
            answer_text = _extract_program_list(raw) or trim_answer(raw)
        else:
            answer_text = _clean_direct_answer(raw)
        return {"answer": answer_text, "sources": sources, "university": uni, "hits": hits}


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    rag = RAG()
    result = rag.answer(question)
    print("\nANSWER:\n" + result["answer"])
    if result["university"]:
        print(f"\n[filtered to: {config.UNIVERSITY_NAMES[result['university']]}]")
    print("\nSOURCES:")
    for s in result["sources"]:
        print("  -", s)


if __name__ == "__main__":
    main()
