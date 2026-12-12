"""
Shared text preprocessing for training (train.py) and the web app (app.py).
Keeping it in ONE file guarantees the app cleans text exactly like training did.
"""
import json
import re

# ---- stopwords: NLTK, with a safe fallback if NLTK data cannot be downloaded ----
try:
    import nltk
    from nltk.corpus import stopwords

    try:
        STOP_WORDS = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        STOP_WORDS = set(stopwords.words("english"))
except Exception:  # pragma: no cover
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    STOP_WORDS = set(ENGLISH_STOP_WORDS)

# ---- Step 1: pull the real passage out of the dataset's "prompt-style" text ----
# Every row looks like:  [chat tokens] + instruction + PASSAGE + answer options + (sometimes) the answer.
# The passage always starts at "SUMMARY:" and we cut it off at the FIRST sign of the options/answer part.
_CHAT = re.compile(r"<\|[^|>]*\|>")
_SYSTEM = re.compile(r"I['’]m a language model created by the ALEA Institute\.?", re.I)
_INSTR_SENT = re.compile(
    r"[^.?!\n]*\b(?:reply with|respond only|answer with|answer in one|give (?:just|only|the letter)|"
    r"return json|choose from the options|option letter|option text)\b[^.?!\n]*[.?!]?",
    re.I,
)
_LABEL = r"(?:final rule|proposed rule|rule|notice)"
_CUT_PATTERNS = [
    re.compile(r'(?m)^[ \t]*(?:"""|```)'),                       # closing fence of the passage
    re.compile(r"<\|"),                                          # chat tokens: <|eot|>, <|assistant|>
    re.compile(r"(?im)^[ \t>*#-]*(?:candidates|choose one(?: of)?|possible answers|answer choices|"
               r"options?|choices?|pick one|select one|categories|labels)\b[^\n]*:[ \t]*$"),   # "Candidates:"
    re.compile(r"(?im)^[ \t]*(?:[•*\-]|\(?[A-Da-d][\)\.])[ \t]*" + _LABEL + r"\b"),       # "* Rule", "A) Notice"
    re.compile(r"(?im)^(?=.{0,120}$)(?=.*\bproposed rule\b)(?=.*\bnotice\b).*$"),        # short one-line option list
    re.compile(r"(?im)^[ \t]*(?:answer|label|type|document type|response)\s*:"),         # "Answer: ..."
]
_FENCE = re.compile(r'(?m)^[ \t]*(?:"""|```|</?text>|\[Task\]|Task:|Instruction:|Question:|Q:)[ \t]*')
_MARKER = re.compile(r"(?im)^[ \t]*(?:passage|excerpt|text|example)\s*:[ \t]*")

# words that should NEVER be left inside a cleaned passage (used by train.py to double-check)
_LEAK = re.compile(
    r"<\||\"type\"|\bcandidates\s*:|\bpossible answers\b|\bchoose one\b|\banswer choices\b|"
    r"this excerpt is from|\bit is an? (?:final |proposed )?(?:rule|notice)\b|"
    r"^\s*(?:[•*\-]|\(?[A-D][\)\.])\s*(?:final rule|proposed rule|rule|notice)\b|"
    r"(?:\(?[A-D][\)\.]\s*(?:rule|notice|proposed rule)\s*){2,}",
    re.I | re.M,
)


def has_leak(passage):
    """True if instruction / options / answer text is still inside the passage."""
    return bool(_LEAK.search(str(passage)))


def extract_passage(text, gold=None):
    """Keep ONLY the Federal Register passage: drop instruction, chat tokens, answer options and the answer."""
    t = str(text)
    if gold:
        try:
            q = json.loads(gold).get("question") if isinstance(gold, str) else gold.get("question")
            if q:
                t = t.replace(q, " ")
        except Exception:
            pass
    t = _SYSTEM.sub(" ", t)

    # 1) start of passage
    idx = t.find("SUMMARY:")
    if idx >= 0:
        t = t[idx:]
    else:
        t = _CHAT.sub(" ", t)
        t = _INSTR_SENT.sub(" ", t[:300]) + t[300:]

    # 2) end of passage = earliest sign of options / answer
    cut = len(t)
    for pat in _CUT_PATTERNS:
        m = pat.search(t, 1)
        if m and m.start() < cut:
            cut = m.start()
    t = t[:cut]

    t = _CHAT.sub(" ", t)
    t = _MARKER.sub("", t)
    t = _FENCE.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


# ---- Step 2: classic NLP cleaning used before TF-IDF ----
_URL = re.compile(r"https?://\S+|www\.\S+")
_NON_LETTER = re.compile(r"[^a-z\s]")


def clean_text(text):
    """lowercase -> remove URLs/numbers/punctuation -> tokenize -> remove stopwords -> join."""
    t = str(text).lower()
    t = _URL.sub(" ", t)
    t = _NON_LETTER.sub(" ", t)
    tokens = [w for w in t.split() if len(w) > 1 and w not in STOP_WORDS]
    return " ".join(tokens)
