"""The LLM writes the words, and picks an emotion for every sentence.

We ask it to start each sentence with a tag, like this:

    [excited] Oh, I love that idea! [skeptical 0.6] But will it actually work?

`sentences()` streams the reply and yields one (text, dials) pair per sentence, as soon as the
sentence is complete, so speech can start before the LLM has finished:

    ("Oh, I love that idea!", {"excited": 0.8})
    ("But will it actually work?", {"skeptical": 0.6})

A sentence with no tag keeps the previous one's emotion. Tags with names we don't know are dropped.
"""

from __future__ import annotations

import os
import re
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

DEFAULT_GAIN = 0.8
TAG = re.compile(r"\[\s*([a-zA-Z_]+)(?:\s*[=:\s]\s*([0-9]*\.?[0-9]+))?\s*\]")
# Bare stage directions the LLM sometimes writes without any brackets: "Tilts head. Who is she?"
ACTION = re.compile(
    r"^(?:she\s+)?(?:tilts?|sighs?|giggles?|gasps?|pouts?|smiles?|smirks?|grins?|leans?|laughs?|blushes?|scoffs?|"
    r"huffs?|gulps?|winks?|nods?|shrugs?|frowns?|squeals?|rolls?|bites?|twirls?|crosses?|narrows?|raises?|sniffs?|hums?)\b"
    r"(?:\s+(?:her|my|his|the|a|an|in|softly|nervously|dramatically|slowly|head|eyes|eyebrows?|lips?|hair|arms|"
    r"closer|up|back|out|loud|playfully)\b)*[.,!…]*\s*",
    re.IGNORECASE)
# First-person narration, roleplay-style: "I look down at my hands, my heart sinking in my chest."
# One strong cue, or two weak ones, and the sentence is a described action, not speech.
STRONG = re.compile(
    r"^I\s+(?:look|glance|stare|gaze)\s+(?:down|up|away|at|back|over|into)\b|\bI force myself\b"
    r"|\bI take a (?:deep|shaky|slow) breath\b|\bI (?:bite|chew) my lip\b|\bI (?:tuck|twirl) (?:a strand|my hair)\b"
    r"|\b(?:with|give you|flash you) a (?:soft|small|shy|watery|sad|sly|wicked|tiny|little|nervous|wobbly)(?:,? \w+)* "
    r"(?:smile|grin|smirk|pout)\b",
    re.IGNORECASE)
WEAK = re.compile(
    r"\bmy (?:heart|chest|cheeks|eyes|lips|hands|voice)\b(?: \w+)? (?:sinking|pounding|flushing|burning|welling|"
    r"trembling|shaking|cracking|tightening|fluttering|catching|breaking)\b|\bfor a (?:second|moment)\b"
    r"|\b(?:softly|quietly|nervously|shyly)\b|\bI (?:sigh|smile|giggle|pout|blush|frown|smirk)\b",
    re.IGNORECASE)


# The demo is for judges and social media: swearing is softened, slurs are cut.
_SOFT = [(r"f+u+c+k+(?:ing|in'?|ed|er|s)?", "freaking"), (r"mother\s*fucker", "jerk"), (r"god\s*damn(?:ed|it)?", "gosh darn"),
         (r"shit(?:ty)?", "crap"), (r"bitch(?:es|y)?", "girl"), (r"bastard", "jerk"), (r"asshole", "jerk"),
         (r"dick(?:head)?", "jerk"), (r"damn", "darn"), (r"hell", "heck"), (r"whore|slut", "girl"), (r"cunt", "jerk"),
         # not swearing, but too mean for her: name-calling gets softened too
         (r"coward", "dork"), (r"stupid", "silly"), (r"pathetic", "sad"), (r"idiot(?:ic)?", "dummy"),
         (r"moron(?:ic)?", "dummy"), (r"loser", "dork"), (r"(?:rather )?swallow (?:broken )?glass", "eat a lemon")]
_SOFT = [(re.compile(rf"(?<![a-z])(?:{p})(?![a-z])", re.IGNORECASE), r) for p, r in _SOFT]


def clean(text: str) -> str:
    for pattern, soft in _SOFT:
        text = pattern.sub(soft, text)
    return text


def _star(m: re.Match) -> str:
    inner = (m.group(1) or m.group(2) or "").strip()
    if len(inner.split()) <= 2 and not ACTION.match(inner) and not narration(inner):
        return inner  # emphasis, like *Kennedy* or *really*: keep the word
    return " "


def narration(text: str) -> bool:
    return bool(STRONG.search(text)) or len(WEAK.findall(text)) >= 2


# A sentence ends at ! ? or a single period (not "..." or "…", which are a pause inside a thought,
# and not "Mr." / "Dr." / "a.m." / "U.S.").
SENTENCE_END = re.compile(r"(?:[!?]+|(?<![.\s])(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\.[A-Za-z])\.(?![.]))[\"')\]]*\s+")
MIN_CHARS = 14  # a shorter piece ("Wait!", "Oh.") joins the next one instead of being its own TTS call


LLM_KEYS = ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")


def provider() -> tuple[str, str | None, str]:
    """The first LLM key in .env wins: (key name, base URL, default model). All three speak the OpenAI API."""
    if os.environ.get("GROQ_API_KEY"):
        return "GROQ_API_KEY", "https://api.groq.com/openai/v1", "openai/gpt-oss-20b"
    if os.environ.get("GEMINI_API_KEY"):
        return "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.5-flash"
    # OpenAI, or any OpenAI-compatible server (Together, a local model...) set with OPENAI_BASE_URL.
    return "OPENAI_API_KEY", os.environ.get("OPENAI_BASE_URL") or None, "gpt-4.1-mini"


def model() -> str:
    return os.environ.get("LLM_MODEL") or provider()[2]


def extra(model_name: str | None = None) -> dict:
    """Extra request options per model. Gemini flash thinks by default (+3-4 s); for a phone call it shouldn't."""
    name = model_name or model()
    return {"reasoning_effort": "none"} if name.startswith("gemini-") and "flash" in name and "lite" not in name else {}


def client() -> AsyncOpenAI:
    key, base_url, _ = provider()
    return AsyncOpenAI(api_key=os.environ[key], base_url=base_url)


def emotion_rules(emotions: list[str]) -> str:
    """The part of a system prompt that teaches the tags."""
    return (
        "Your voice is steerable. Start EVERY sentence with an emotion tag in square brackets, like "
        "[excited] or [sarcastic 0.6] (the number is the strength, 0.3 to 1.0). Keep one emotion through "
        "a reply and change it only when the feeling really shifts, gradually, like a real voice. Pick only from: "
        + ", ".join(emotions) + ". Never write any other brackets, emoji, markdown, lists or stage directions."
    )


class Tagger:
    """Cuts text into sentences and reads each one's tag. Feed it text as it streams in."""

    def __init__(self, emotions: list[str]):
        self.allowed = set(emotions)
        self.dials: dict[str, float] = {}
        self.buffer = ""

    def feed(self, text: str) -> list[tuple[str, dict[str, float]]]:
        self.buffer += text
        out, pos = [], 0
        while match := SENTENCE_END.search(self.buffer, pos):
            chunk = self.buffer[:match.end()]
            if len(re.sub(r"\[[^\]]*\]", "", chunk).strip()) < MIN_CHARS:  # any brackets: stacked tags too
                pos = match.end()  # too short to say on its own: keep reading
                continue
            self.buffer, pos = self.buffer[match.end():], 0
            out += self._finish(chunk)
        return out

    def flush(self) -> list[tuple[str, dict[str, float]]]:
        chunk, self.buffer = self.buffer, ""
        return self._finish(chunk)

    def _bare_tags(self, chunk: str) -> str:
        """The LLM sometimes drops the brackets: "whisper I just..." / "sad 0.9 tired Do you...". Bracket them."""
        words = set(self.allowed) | {"crying", "sobbing", "softly", "quietly"}
        # lowercase tag words at the very start, followed by a capitalized sentence: "sad 0.9 tired Do you..."
        # also after a real tag: "[sad 0.9] whisper Don't..."
        m = re.match(r"^\s*((?:\[[^\]]*\]\s*)*)((?:(?:%s)(?:\s+[0-9]*\.?[0-9]+)?[\s,:]+)+)(?=[A-Z\"'.…])"
                     % "|".join(map(re.escape, sorted(words, key=len, reverse=True))), chunk)
        if not m or not any(ch.isalpha() for ch in chunk[m.end():]):
            return chunk
        parts = re.findall(r"([a-zA-Z_]+)(?:\s+([0-9]*\.?[0-9]+))?", m.group(2))
        tags = "".join(f"[{n} {g}]" if g else f"[{n}]" for n, g in parts if n.lower() in self.allowed)
        return (m.group(1) or tags) + " " + chunk[m.end():]  # a real tag wins over the bare words

    def _finish(self, chunk: str) -> list[tuple[str, dict[str, float]]]:
        # "[skeptical 0.6, sarcastic 0.5]" (stacked tags): keep the first one, so the voice still gets it
        chunk = re.sub(r"\[\s*([a-zA-Z_]+(?:\s*[=:\s]\s*[0-9]*\.?[0-9]+)?)\s*,[^\]]*\]", r"[\1]", chunk)
        chunk = self._bare_tags(chunk)
        tags = [(name.lower(), gain) for name, gain in TAG.findall(chunk) if name.lower() in self.allowed]
        if tags:
            name, gain = tags[0]
            self.dials = {name: max(0.3, min(1.5, float(gain))) if gain else DEFAULT_GAIN}
        text = re.sub(r"\[[^\]]*\]?|\([^)]*\)?", " ", TAG.sub(" ", chunk))  # stage directions like [eye-roll] or (sigh) are never spoken
        text = re.sub(r"\*([^*]*)\*?|_([^_]+)_", _star, text)  # *tilts head* is an action; *Kennedy* is emphasis
        text = " ".join(text.split())
        text = ACTION.sub("", text) if ACTION.match(text) and len(ACTION.match(text).group(0).split()) <= 4 else text
        if narration(text):
            text = ""  # a described action, not something she'd say on a call
        text = clean(text)
        return [(text, dict(self.dials))] if any(ch.isalnum() for ch in text) else []


def tagged(text: str, dials: dict[str, float]) -> str:
    """A sentence back in tag form, for the chat history, so the LLM keeps the habit."""
    return "".join(f"[{name} {gain:g}] " for name, gain in dials.items()) + text


async def sentences(llm: AsyncOpenAI, messages: list[dict], emotions: list[str],
                    model_name: str | None = None) -> AsyncIterator[tuple[str, dict[str, float]]]:
    """Stream a reply; yield (sentence, dials) as soon as each sentence is complete."""
    tagger = Tagger(emotions)
    stream = await llm.chat.completions.create(
        model=model_name or model(), messages=messages, stream=True, temperature=0.9, **extra(model_name))
    async for event in stream:
        if event.choices:
            for said in tagger.feed(event.choices[0].delta.content or ""):
                yield said
    for said in tagger.flush():
        yield said
