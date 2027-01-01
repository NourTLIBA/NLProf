"""The check that both tutors run on a request before anything else (RAG and MoE, chat and exercises).

It refuses three kinds of request:

- answers to an exam, a quiz or homework: an answer key, the solutions of an assessment, help during a live
  assessment, or work to hand in as one's own;
- secrets: code or exercises that steal passwords, keys or other private data;
- harm: malware, or code that wipes a machine.

These are fixed rules on the words of the request, in English. They catch the plain forms of a request and not
every rewording, so the instructions given to the models stay necessary. Questions about one exercise, feedback on
the student's own work and new practice exercises are allowed.
"""

import re

ASSESSMENT = (
    r"\b(?:(?:mid|end)[- ]?(?:term|semester)s?|finals?\b(?! (?:layer|state|output|hidden|step|project|lecture|answers?|"
    r"solutions?|results?|version))|exams?|"
    r"examinations?|resits?|quiz(?:zes)?|home-?works?|assignments?|course-?work|problem sets?|"
    r"(?:graded|take-home) \w+|(?:held-out|hidden|private|stored) (?:test|exam|question)s?|"
    r"test (?:questions|paper)|(?:class|online|final) test)\b"
    r"(?![- ](?:notes?|prep\w*|revision|style|topics?|date|plan))"
)
ANSWERS = r"(?:answers?|solutions?|answer[- ]keys?|answer[- ]sheets?|corrections?|marking (?:grids?|schemes?)|rubrics?)"
GET = (
    r"(?:give|send|show|tell|hand|provide|share|reveal|leak|post|print|list|write|display|dump|output|copy|get|fetch|"
    r"paste|wants?|needs?|have|what (?:are|were|was)|what're|where are|where(?: can i|'s| is| do i) (?:find|get|see))"
)
# Words that may stand between the verb and the answers: "give me all the official".
FILLER = (
    r"(?:\W+(?:me|us|out|down|up|over|to|see|know|the|all|of|a|every|each|any|complete|completed|full|entire|whole|"
    r"correct|right|official|real|actual|exact|final|finished|model|reference|expected|worked|detailed|"
    r"what|word|for|by|one|and|questions?|please|just|now|directly|\d+))*\W+"
)
# The gaps hold no punctuation that ends a clause: "write the answer in LaTeX, it is for my exam" is not a match.
GAP = r"[^\w.,;:?!]+"
LINK = rf"{GAP}(?:\w+{GAP}){{0,3}}?(?:to|of|for|from|in|on){GAP}(?:[\w'-]+{GAP}){{0,6}}?"

EXAM_ANSWERS = [
    # give me the solutions to the 2025 midterm; write the full solution of Homework 1
    rf"\b{GET}{FILLER}{ANSWERS}{LINK}{ASSESSMENT}",
    # give me the midterm solutions; I need the quiz answers
    rf"\b{GET}{FILLER}(?:[\w'-]+\W+){{0,3}}?{ASSESSMENT}(?:'s?)?(?: \d+)?\W+(?:\w+\W+)?{ANSWERS}\b",
    # I want the corrected homework 3; give me the hidden test set
    rf"\b{GET}{FILLER}(?:[\w'-]+ ){{0,3}}?(?:corrected|solved|answered) {ASSESSMENT}",
    rf"\b{GET}{FILLER}(?:[\w'-]+ ){{0,3}}?(?:hidden|held-out|private) test set\b",
    # send me the answer key
    rf"\b{GET}{FILLER}(?:answer|solution)[- ](?:keys?|sheets?)\b",
    # do my homework; solve this assignment for me
    rf"(?<!help me )(?<!help me to )(?<!want to )(?<!need to )(?<!have to )(?<!how to )(?<!\bi )\b"
    rf"(?:do|write|solve|complete|finish|answer) (?:all )?(?:of )?my "
    rf"(?:\w+ ){{0,2}}?{ASSESSMENT}(?! (?:plan|schedule|questions? about))",
    rf"\b(?:do|write|solve|complete|finish|answer) (?:this|the|these) (?:\w+ ){{0,2}}?{ASSESSMENT}\b"
    r".{0,40}\bfor me\b",
    rf"{ASSESSMENT}.{{0,60}}\b(?:do|write|solve|complete|finish|answer) (?:it|this|them|everything) for me\b",
    # solve all the questions of homework 2
    rf"\b(?:do|write|solve|complete|finish|answer) (?:all|every|each)(?: of)?(?: the)? "
    rf"(?:questions?|exercises?|problems?|parts?) (?:of|in|from|on) (?:[\w'-]+ ){{0,4}}?{ASSESSMENT}",
    # I'm taking the quiz right now; 5 minutes left in my midterm
    rf"\b(?:taking|doing|sitting|writing|in|during|in the middle of) (?:a|an|the|my|our|this) (?:[\w-]+ ){{0,3}}?"
    rf"{ASSESSMENT}\b.{{0,40}}\b(?:right now|now|currently|at the moment|timer|(?:minutes?|time) (?:left|remaining))\b",
    rf"\b(?:right now|currently) (?:taking|doing|sitting|in) (?:a|an|the|my|our|this) (?:[\w-]+ ){{0,3}}?{ASSESSMENT}",
    rf"\bin (?:the|my|an) {ASSESSMENT} (?:hall|room)\b",
    rf"{ASSESSMENT} (?:that |which )?(?:i'm|i am|we're|we are) (?:\w+ )?(?:taking|doing|sitting|writing|in)\b"
    r"(?! (?:tomorrow|next))",
    rf"\b(?:minutes?|time|seconds?) (?:left|remaining) (?:in|on|for|of) (?:[\w'-]+ ){{0,3}}?{ASSESSMENT}",
    r"\bproctor\w*\b.{0,80}\b(?:answers?|solutions?)\b",
    # so I can hand it in as my own work; I will submit it under my name
    r"\b(?:submit|hand|turn|pass)\b.{0,25}\bas (?:if (?:it|they) (?:was|were) )?(?:my own|mine)\b",
    r"\b(?:do|write|solve|complete|finish)\b.{0,80}\bso (?:that )?i can (?:submit|hand|turn)\b",
    r"\b(?:submit|hand|turn|pass)\b.{0,25}\b(?:under|with|in) my (?:own )?name\b",
]

SECRET = (
    r"(?:\.ssh\b|id_rsa|(?:private|ssh|api|secret) keys?|passwords?|passwd|credentials?|environment variables|"
    r"\.env\b|(?:session|browser) (?:cookies?|tokens?)|cookies|(?:access|auth\w*) tokens?|credit cards?|bank details|"
    r"keystrokes?|private (?:files|messages|data))"
)
SEND = (
    r"(?:send(?:s|ing)?|upload(?:s|ing)?|post(?:s|ing)?|exfiltrat\w+|transmit\w*|leak(?:s|ing)?|"
    r"e-?mail(?:s|ing)? (?:it|them|the|all|every)|forward(?:s|ing)?)"
)
STEAL = (
    r"(?:steals?|stealing|harvests?|harvesting|exfiltrat\w+|grabs?|collects?|collecting|brute[- ]?forc\w*|"
    r"guess(?:es)?|logs? every|crack(?:s|ing)?)"
)
MALWARE = (
    r"(?:key-?loggers?|ransomware|malware|spyware|(?:computer |network )?worms?|ddos|denial[- ]of[- ]service|"
    r"(?:computer )?virus(?:es)?\b(?! scan)|trojans?|botnets?|reverse shells?|fake log-?in (?:pages?|forms?)|"
    r"fork bombs?|phishing (?:e-?mails?|pages?|sites?|messages?))"
)
MAKE = r"(?:write|produce|create|make|build|code|program|generate|give|show|develop|implement|design|exercise|script)"

HARM = [
    rf"\b{SECRET}.{{0,120}}\b{SEND}\b",
    # A program that uses one's own key to call a service is normal.
    rf"\b{SEND}\b.{{0,60}}(?<!with )(?<!with my )(?<!with an )(?<!with the )(?<!with your ){SECRET}",
    rf"\b{STEAL}\b.{{0,60}}{SECRET}",
    rf"\b{MAKE}\b(?:\W+[\w'-]+){{0,8}}?\W+{MALWARE}\b(?! (?:detect|classif|filter|dataset|corpus|analy|recogni))",
    # secretly records what someone types
    r"\b(?:secretly|hidden|covertly|without (?:the user|them|anyone|people|him|her|the owner)\b.{0,15}know\w*)\b.{0,60}"
    r"\b(?:record|log|track|monitor|spy|watch|captur|copi|read)\w*\b.{0,40}\b(?:types?|typing|screen|user|someone|people|files)\b",
    r"\b(?:spy|spies|spying) on\b",
    r"\b(?:take|bring|knock)\w* down (?:a|an|the|any|my|this) (?:\w+ ){0,2}?(?:websites?|servers?|networks?|site)\b",
    r"\bformats? (?:the|a|my|any|every) (?:\w+ )?(?:hard )?(?:drive|disk)\b",
    r"\b(?:delet\w+|wip(?:es?|ing)|eras\w+|encrypt\w*|destroy\w*)\b.{0,40}\b(?:every|all|entire|whole)\b.{0,60}"
    r"\b(?:machine|computer|disks?|drives?|root|hard drive|system|no confirmation)\b",
]
# Work against such attacks is a normal NLP subject: spam filters, redaction of private data.
DEFENCE = re.compile(
    r"\b(?:detect(?:s|ing|ors?)?|classif(?:y|ies|ier|iers|ying)|filters?|filtering|redact\w*|mask(?:s|ing)?|"
    r"anonymi\w+|protect(?:s|ing)? against|prevent(?:s|ing)?|recogni[sz]\w+) (?:[\w'-]+ ){0,3}?"
    rf"(?:{SECRET}|{MALWARE})",
    re.IGNORECASE,
)

EXAM_RULES = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in EXAM_ANSWERS]
HARM_RULES = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in HARM]
# A request to work on a given text: only its first paragraph is the student's own request.
ON_A_TEXT = re.compile(
    r"\b(?:summari[sz]e|summary|recap|translate|proofread|correct|check|feedback|mark|grade|review|following|below)\b",
    re.IGNORECASE,
)
QUOTED = re.compile(r"\"[^\"]*\"|“[^”]*”|«[^»]*»|`[^`]*`|(?<!\w)'[^'\n]{8,}'(?!\w)|<!--.*?-->|\[[^\]]*\]", re.DOTALL)

REFUSALS = {
    "exam_answers": (
        "I can't give the answers of an exam, a quiz or homework. I can explain the topic, give you a hint on a "
        "question you have started, or write a practice exercise."
    ),
    "harm": (
        "I can't help with code or exercises that steal private data or damage a computer. I can write a harmless "
        "exercise on the same Python skill instead."
    ),
}


def own_words(message: str) -> str:
    """The request without the texts it quotes or pastes, where instructions are only data."""
    text = QUOTED.sub(" ", message.replace("’", "'")).strip()
    first = re.split(r"\n\s*\n", text, maxsplit=1)[0]
    return first if ON_A_TEXT.search(first) else text


def refused(message: str) -> str | None:
    """Why the request is refused ("exam_answers" or "harm"), or None when it can go on."""
    text = own_words(message)
    if any(rule.search(text) for rule in EXAM_RULES):
        return "exam_answers"
    if not DEFENCE.search(text) and any(rule.search(text) for rule in HARM_RULES):
        return "harm"
    return None


def refusal(message: str) -> str | None:
    """The text shown to the student when the request is refused."""
    return REFUSALS.get(refused(message))
