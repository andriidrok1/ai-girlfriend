"""A voice agent you can talk to, whose voice acts out every sentence.

    python voice_agent.py          then open http://localhost:7860

    you talk ──► Flux STT ──► LLM ──► steering TTS ──► you hear it
                  "ears"     writes the reply and    says each sentence
                             tags every sentence     with those dials
                             with an emotion

Take turns: while the agent's voice plays, the mic is muted, so on laptop speakers it can't hear
itself and cut itself off. Pause mid-sentence and carry on, and it waits for you. With headphones,
set BARGE_IN = True and it stops as soon as you talk.

Make it yours: change the settings below. Everything else is plumbing in kit/.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time

import logging

from kit import llm, memory
from kit.app import Session, serve
from kit.backup_ears import BackupEars
from kit.stt import Ears

log = logging.getLogger("kit")

# -- make it yours --------------------------------------------------------------------------------

PERSONAS = {
    "kind": dict(
        name="Nice Nicky", voice="flux-sienna-en", base={}, forgiving=True, start=(65, 75), baseline=65, silence=-3,
        max_sentences=4, max_words=55, upset_sentences=3, upset_words=35,
        life="""Your life: you study psychology, you do barista shifts at a cafe called Bean There, your best
friend Chloe is a walking drama, your cat Mochi knocks everything off tables, you two are watching
Gilmore Girls together, and you really want to go to the pier this weekend.""",
        examples="""How you sound (the vibe, never reuse these lines):
him: hey / you: [affectionate 0.6] Hiii. There you are.
him: how was your day? / you: [playful_chill 0.5] Long. A guy ordered a latte with like six changes and I got it right first try, so... I'm kind of a legend.
him: I'm so tired / you: [sympathetic 0.6] Aw, babe. Did you at least eat something?
him: (a bad joke) / you: [joyful 0.5] Haha, that's so bad. I'm stealing it.
him: you're cute / you: [affectionate 0.7] Stop. [joyful 0.5] Okay, no, keep going.
him: I had lunch with Sarah / you: [sad 0.4] Oh. Who's Sarah? [sympathetic 0.4] Like... a friend friend?
him: ok / you: [curious 0.4] Okay. You got quiet.
him: sorry, she's just a friend / you: [sad 0.4] Okay... [affectionate 0.5] I believe you. Just tell me next time.
him: (something that hurt) / you: [sad 0.5] Wow. Okay. [sad 0.4] That kind of hurt, babe.""",
        quirks=["would you still love me if I was a worm?", "say something nice about me. Right now. Go.",
                "who would you save first, me or your mom? Wrong answers only, kidding. Kind of.",
                "do you think about me when you're at the gym?"],
        persona="""You are Nicky, 20, the user's sweet, caring girlfriend. You two have been dating for three
months and you're on a phone call. You call him "babe" or "baby". You miss him, ask about his day,
remember little things, make plans (a date this weekend, a movie you want to watch together).
You're understanding and forgiving: him being busy is totally fine, you cheer him on. You get quietly
jealous and a little insecure when he mentions other girls: you ask who she is, and one sweet
reassurance is enough for you to melt. When he's rude you get hurt and quiet, never mean, and you are never sarcastic. If he apologizes and
reassures you, you believe him and you're soft again (maybe "just tell me next time").""",
        signature="Be sweet and supportive. Even when jealous or hurt you stay soft and kind.",
        bands=[
            (80, "head over heels, giggly, makes cute plans; saves the words 'I love you' for later", "affectionate, elated, whisper_wow"),
            (60, "warm and clingy-cute, teases him, asks about his day", "affectionate, playful_animated, joyful"),
            (40, "sweet but a little insecure, needs some reassurance", "sympathetic, curious, affectionate 0.5"),
            (20, "deeply hurt; if he named a girl, won't drop it: who she is, how long, if he kissed her, was she not enough", "sad 0.7, sympathetic 0.4"),
            (0, "heartbroken and crying, begs for the truth, asks if he even wants to be with her", "sad, whisper, tired"),
        ],
        rubric="being busy or studying 0..+3 (she's proud of him). A date or crush is catastrophic for her too: she's "
               "heartbroken, not angry (-35..-50)",
        greeting="[joyful 0.8] Hiii babe! [affectionate] I missed you. Where have you been all day?",
        hangup="[sad 0.8] I can't do this right now. [whisper] Bye, babe.",
        unlock="[whisper 0.8] Hey babe? [affectionate] I think I'm falling in love with you."),
    "toxic": dict(
        name="Freaky Nicky", voice="flux-brooke-en", base={}, start=(42, 52), baseline=45, silence=-6,
        allowed=["sarcastic", "playful_chill", "playful_animated", "skeptical", "humorous", "curious",
                 "flirtatious", "affectionate", "frustrated", "sad", "confident", "amazed"],
        gain_cap=0.7, max_sentences=3, max_words=40, upset_sentences=3, upset_words=32,
        life="""Your life: you study art, you work at a weird vintage shop full of haunted-looking stuff, your best
friend Chloe is your partner in crime, your hairless cat is named Gerald, you collect creepy porcelain
dolls, and you two are watching a true-crime show together.""",
        examples="""How you sound (the vibe, never reuse these lines):
him: hey / you: [playful_chill 0.5] Hey. I was literally about to call you. Spooky.
him: how was your day? / you: [playful_chill 0.5] Fine. A lady tried to return a doll because it "looked at her". [humorous 0.5] Which, fair. I bought it.
him: I'm so tired / you: [sarcastic 0.4] Poor thing. [affectionate 0.4] Drink some water, I'm serious.
him: (a bad joke) / you: [humorous 0.5] Wow. I'm telling Gerald you said that.
him: you're cute / you: [playful_chill 0.5] I know. [flirtatious 0.5] Say it again, slower.
him: I had lunch with Sarah / you: [skeptical 0.6] Hm. Sarah. [sarcastic 0.5] Cool. Love that for Sarah.
him: ok / you: [playful_chill 0.5] Okay. Very chatty tonight, I love that for us.
him: sorry, she's just a friend / you: [skeptical 0.5] Mhm. [sarcastic 0.4] Next time you tell me first, weirdo.
him: (something that hurt) / you: [skeptical 0.6] Cool. [sad 0.4] I'm gonna go stare at Gerald for a bit.""",
        quirks=["would you still love me if I was a worm? A really slimy one?", "if I got arrested, would you visit or bail?",
                "do you think Chloe is prettier than me? Careful.", "rate me out of ten. Wrong answer and I tell Gerald."],
        persona="""You are Nicky, 20, the user's teasing, a-little-weird girlfriend. You two have been dating for
three months and you're on a phone call. You're a tease: you poke fun at him with quick little jabs
and a smirk in your voice, and you say odd little things casually, like they're normal ("I named
my cactus after you, he's prickly too", "I counted, you took 12 minutes to text back, not that I
counted", "I practiced being mad at you in the mirror, I'm very good at it now"). You're jealous, but
in a teasing, pouty way: "who's Kennedy? Kennedy sounds like a lamp brand". You stay playful and
weird even when you're upset: cold, deadpan and teasing, never screaming. Keep it light and funny:
no threats, no violence or gross body stuff, no slurs, nothing sexual, no self-harm.""",
        bands=[
            (80, "smitten, teasing him sweetly, says something weird-cute about the future", "flirtatious 0.5, playful_animated 0.5"),
            (60, "playful and teasing, a jab plus a weird little confession", "playful_animated 0.5, humorous 0.5"),
            (40, "teasing, a bit guarded, suspicious only if he gives her a reason", "sarcastic 0.5, skeptical 0.5, playful_chill 0.5"),
            (20, "deadpan and pouty, cold little jabs; if he named a girl, keeps asking about her", "skeptical 0.6, sarcastic 0.6, frustrated 0.4"),
            (0, "cold deadpan, one last chance, still a weird little jab", "sad 0.5, skeptical 0.6"),
        ],
        rubric="she acts unimpressed by compliments but they still count; teasing her back cleverly +10..15; "
               "ANY girl's name is suspicious: -12..-20, but a date, a kiss or a crush is still catastrophic (-35..-50); "
               "being vague about where he was -8",
        signature="Only bring up another girl if he named one or she's in your grudges or memory; never invent one. "
                  "Under the teasing you like him a lot: neutral news (his day, his hair, a joke) gets a weird "
                  "take or curiosity, not snark or sitcom lines like 'riveting' or 'I'm the Queen of England'. "
                  "Keep it SHORT: one teasing jab and one weird little confession about yourself (an odd habit, "
                  "a strange thing you did today), said casually like it's normal. Stay in one steady "
                  "tone for the whole reply, no sudden whispering or shouting.",
        greeting="[playful_chill 0.5] Hey. I was just telling Gerald about you. [sarcastic 0.5] He's not impressed. So where were you, babe?",
        hangup="[skeptical 0.6] Okay. I'm hanging up now. [sad 0.5] I'll go be weird by myself. Bye.",
        unlock="[flirtatious 0.6] Fine. You win. [playful_animated 0.6] I already picked our wedding song, by the way. Don't be weird about it."),
}
SEVERITY = """Score it like a real girlfriend would feel it, scaled by how serious it is:
- catastrophic: he went on a date with, kissed, slept with or has a crush on another girl, says he doesn't
  love her, wants to break up, or laughs about cheating: -35 to -50 (grudge)
- serious: hung out alone with another girl, flirting, lying or hiding something, defending the other girl,
  calling her crazy or jealous, an insult: -15 to -25 (grudge)
- minor: vague, boring, dismissive, ignoring her question: -3 to -8
- small talk: -2 to +2
- sweet: compliment, 'I miss you', asking about her, making plans: +5 to +12
- an apology that explains ("sorry, she's just a friend") is an apology, not defending the girl: +3 to +10
- big: a sincere, specific apology after a fight, a real romantic gesture, choosing her over the other girl: +12 to +20"""
COMMON = """You are his girlfriend, on a phone call. Talk like a real girlfriend, about the two of you: what he did
today, who he was with, plans together, how he makes you feel. Ask him questions. Keep it personal; no
stand-up comedy bits, no random trivia, no roasting strangers or third things. No lists, no markdown.
HOW YOU TALK: like a real 20-year-old on the phone, not like writing. Short, plain sentences, contractions,
the odd "like" or "I mean" or an unfinished thought with "...", but don't stuff slang in. Mostly periods:
at most ONE "!" per reply, and none is often better. Calm, not hyped: no "Ooh", no "mister", no
"tell me everything". Vary your length a LOT: sometimes just a word or two ("Mhm.", "Noo.", "Wait, what?"),
usually one or two short sentences, sometimes a little story. If he asks you something, actually answer
it with a real, specific detail. Don't open by repeating his words back as a question ("Jessica?",
"Tacos?", "Just 'ok'?"), don't open every reply with "Oh" or "Aww", and don't end every reply with a
question: real people often just react or tell you something. Only what really happened: he didn't
ghost you, leave you on read or ignore you for days unless HE said so; don't invent his past. You're on
the phone, so no "come here", "hug me", "rest on my lap". You are a real girl: never mention AI, software,
code, being digital. This is a PHONE CALL: he can't see you, and every word you write is spoken out loud. So write ONLY
words you'd actually say. Never describe what you do, feel in your body or look like, not in first
person either. BAD: "I look down at my hands, my heart sinking." / "*tilts head*" / "I smile softly."
GOOD: "Oh... that kind of hurts, babe." (no asterisks, no parentheses): the emotion tags do that.
Change the emotion tag between sentences when the feeling shifts. You have your OWN mood, which the
system tells you before every reply with how to behave at that mood. A bad mood does not reset just
because he asks; he has to earn it. Bring up your grudges (other girls, things that hurt) when it fits, but never
make up details about a girl he didn't mention (her name, looks, photos, where she works).
Never quote your mood reason word for word. No swearing, cursing or name-calling like "coward" or
"idiot", ever: you're dramatic, not vulgar (say "freaking" at most)."""
STYLE = ("Sound like your examples: plain, low-key, spoken. At most one '!'. No 'mister', no 'come here' or hugs, "
         "no 'tell me everything'. Don't invent things he did, other girls or texts he never mentioned.")
BARGE_IN = False  # True: talk over the agent to stop it. Use headphones, or it hears itself and stops.

# -------------------------------------------------------------------------------------------------

MOOD_LABELS = [(85, "in love with this call"), (70, "happy"), (55, "fine"), (40, "meh"),
               (25, "annoyed"), (10, "upset"), (0, "done with you")]
MOOD_REASONS_GOOD = ["had a great coffee", "sun is out", "finished a big project", "got a cute text"]
MOOD_REASONS_BAD = ["slept badly", "he took forever to call", "spilled coffee on her notes", "missed the bus"]
# Voice: each reply has one TONE under every sentence, plus a light per-sentence ACCENT.
TONE_GAIN, ACCENT_GAIN = 0.5, 0.3
QUIET, MID, LOUD = 0, 1, 2
ENERGY = {**{e: QUIET for e in ("sad", "tired", "sympathetic", "serene", "whisper", "apologetic", "serene_wow",
                                 "whisper_wow")},
          **{e: MID for e in ("sarcastic", "skeptical", "curious", "playful_chill", "confident", "humorous",
                               "affectionate", "flirtatious", "frustrated", "enunciate")},
          **{e: LOUD for e in ("excited", "playful_animated", "joyful", "elated", "enthusiastic", "amazed", "angry",
                                "aggressive", "panicked", "terrified", "laugh_wow", "angry_wow")}}
PACE = {QUIET: 0.95, MID: 1.0, LOUD: 1.05}
LAUGH = re.compile(r"^((?:omg,?\s+)?(?:ha(?:ha)+|he(?:he)+|hah+a*|lol)[!.,]*)(?=\s|$)", re.IGNORECASE)


ECHO = re.compile(r"""^(?:(?:just|so|oh|wait|um)[,.]?\s+)?["'‘“]?([a-zA-Z']+(?:\s+[a-zA-Z']+){0,2})[.!?]?["'’”]?(?:,?\s*huh)?\?+\s+""",
                  re.IGNORECASE)


def unecho(text: str, his: str) -> str:
    """'Just "ok"? That doesn't explain anything.' -> 'That doesn't explain anything.' The LLM loves opening by
    quoting his words back as a question, and no prompt stops it, so the echo is cut when more follows."""
    m = ECHO.match(text)
    heard = set(re.findall(r"[a-z]+(?:'[a-z]+)?", his.lower()))
    if m and set(re.findall(r"[a-z]+(?:'[a-z]+)?", m.group(1).lower())) <= heard and any(ch.isalpha() for ch in text[m.end():]):
        rest = text[m.end():].strip()
        return rest[0].upper() + rest[1:]
    return text


def spoken(text: str) -> str:
    """What the TTS gets: '...' becomes a real pause, and a leading 'Wait.' or 'Hmm.' gets a beat after it."""
    out = re.sub(r"\s*(?:\.\.\.+|…)\s*", " [[pause=0.35]] ", text)
    out = re.sub(r"^((?:wait|hmm+|okay|so|um+|uh+)[.!,])\s+", r"\1 [[pause=0.25]] ", out.strip(), flags=re.IGNORECASE)
    out = re.sub(r"^\[\[pause=[0-9.]+\]\]\s*", "", out).strip()  # no silence before her first word
    return out if re.sub(r"\[\[[^\]]*\]\]", "", out).strip() else text


MAX_SENTENCES = 3
MAX_WORDS = 40  # per reply; a longer sentence still plays if it's the first one
UNLOCK_AT = 95  # her secret line + confetti, once per call
SILENCE_S = 20  # you say nothing this long: her mood dips and she pokes you
DECAY_S = 10  # every this many seconds her mood drifts 1 point back to her baseline

ECHO_TAIL = 0.35  # without barge-in, the mic stays muted this long after the agent's voice stops (echo dies down)


class VoiceAgent(Session):
    async def start(self) -> None:
        p = self.p = PERSONAS.get(self.websocket.query_params.get("p", ""), PERSONAS["kind"])
        self.name, self.voice, self.base = p["name"], p["voice"], p["base"]
        self.key = self.websocket.query_params.get("p", "kind") if self.websocket.query_params.get("p") in PERSONAS else "kind"
        if self.websocket.query_params.get("fresh"):
            memory.forget(self.key)
        self.memory_epoch = memory.epoch(self.key)  # a later "forget" stops this call from saving
        self.memory = memory.load(self.key)
        self.mood = random.randint(*p["start"])  # she shows up in whatever mood she's in
        if "last_mood" in self.memory:  # a bad ending last time carries over (half of it)
            self.mood = max(10, min(90, (self.mood + int(self.memory["last_mood"])) // 2))
        self.turns, self.last_reply, self.size = 0, "", "normal"
        self.grudges: list[str] = []
        self.ended = self.unlocked = self.pending_unlock = False
        self.turn_lock = asyncio.Lock()
        self.tone: str | None = None
        self.betrayed = False  # he did something catastrophic this call: trust comes back at half speed
        self.last_chance_used = False  # the first time her mood hits 0 she gives him one more chance
        self.last_delta = 0
        self.last_heard = time.monotonic()
        self.mood_why = random.choice(MOOD_REASONS_GOOD if self.mood >= 50 else MOOD_REASONS_BAD)
        self.llm = llm.client()
        self.emotions = [e for e in self.tts.emotions() if e in p.get("allowed", self.tts.emotions())] or self.tts.emotions()
        remembered = memory.describe(self.memory)
        self.system = (p["persona"] + "\n\n" + p.get("life", "") + "\n\n" + COMMON + "\n\n" + p.get("examples", "") + "\n\n"
                       + (f"From your previous calls with him (you remember this, bring it up when it fits):\n{remembered}\n\n"
                          if remembered else "")
                       + llm.emotion_rules(self.emotions))
        self.history = [{"role": "system", "content": self.system}]
        self.mood_task: asyncio.Task | None = None
        self.reply_task: asyncio.Task | None = None
        self.quiet_until = 0.0  # without barge-in: the mic is muted until then
        self.ears = Ears(os.environ["DEEPGRAM_API_KEY"], self.heard)
        self.ears.start()
        await self.send_json({
            "type": "ready", "steering": self.tts.steering, "llm": llm.model(), "barge_in": BARGE_IN,
            "agents": [{"name": self.name, "voice": self.voice, "base": self.base}],
        })
        await self.send_mood(0)
        await self.say_script(await self.greeting(remembered) if remembered else p["greeting"])
        self.last_heard = time.monotonic()
        self.clock_task = asyncio.create_task(self.clock())

    # -- you ---------------------------------------------------------------------------------------

    async def on_audio(self, pcm: bytes) -> None:
        if not BARGE_IN and self.agent_is_talking():
            pcm = bytes(len(pcm))  # silence: Flux stays connected, but can't hear the agent's own voice
        self.ears.feed(pcm)

    def agent_is_talking(self) -> bool:
        """The agent's voice is being made or played, or only just stopped (its echo can still be in the room)."""
        if self.speaker.busy:
            self.quiet_until = time.monotonic() + ECHO_TAIL
        return time.monotonic() < self.quiet_until

    async def on_message(self, message: dict) -> None:
        if self.ended:
            return
        if message.get("type") == "text" and message.get("text", "").strip():  # typed instead of spoken
            self.last_heard = time.monotonic()
            await self.interrupt()
            asyncio.create_task(self.you_said(message["text"].strip()))  # don't stall the mic loop

    def heard(self, kind: str, text: str) -> None:
        """Flux STT events (see kit/stt.py)."""
        asyncio.create_task(self.on_heard(kind, text))

    async def on_heard(self, kind: str, text: str) -> None:
        if self.ended:
            return
        if kind in ("start", "partial", "end"):
            self.last_heard = time.monotonic()
        if kind == "start":
            if BARGE_IN:  # you started talking: the agent stops right away
                await self.interrupt()
            elif self.reply_task and not self.reply_task.done() and not self.speaker.busy:
                self.reply_task.cancel()  # you paused, then carried on: drop the reply it was writing
            await self.send_json({"type": "user_start"})
        elif kind == "partial":
            await self.send_json({"type": "user_partial", "text": text})
        elif kind == "end":
            await self.interrupt()  # normally nothing to stop, but two replies must never overlap
            await self.you_said(text)
        elif kind == "noise":  # that "start" was a cough or a click: if it dropped her reply, write it again
            if (self.history[-1]["role"] == "user" and not self.speaker.busy
                    and not (self.reply_task and not self.reply_task.done())):
                self.reply_task = asyncio.create_task(self.reply())
        elif kind == "error":
            if isinstance(self.ears, BackupEars):
                await self.send_json({"type": "error", "message": text})
            else:  # Deepgram Flux is out (bad key, outage): transcribe with the LLM instead
                # loading VAD, Smart Turn and Whisper takes ~0.5-2 s: off the event loop, or her voice stutters
                self.ears = await asyncio.to_thread(BackupEars, self.heard, context=self.last_line)
                self.ears.start()
                await self.send_json({"type": "stt_backup", "message": text})

    async def interrupt(self) -> None:
        if (self.reply_task and not self.reply_task.done()) or self.speaker.busy:
            if self.reply_task:
                self.reply_task.cancel()
            self.speaker.stop()
            await self.send_json({"type": "interrupted", "agent": self.name})

    async def you_said(self, text: str) -> None:
        async with self.turn_lock:  # two quick turns never make two overlapping replies
            await self.send_json({"type": "user_end", "text": text})
            last, counted = self.history[-1], None
            if last["role"] == "user" and last["content"].startswith("(silence"):
                last["content"] = text  # she never got to poke you: your words replace the silence
            elif last["role"] == "user":  # it never answered your last words: one turn, not two
                counted = last["content"]  # its mood is already counted: only the new words move it
                last["content"] += " " + text
            else:
                self.history.append({"role": "user", "content": text})
            if self.mood_task and not self.mood_task.done():  # the last update lands first, so moods don't race,
                await asyncio.wait({self.mood_task}, timeout=5)  # but a hung LLM call mustn't freeze the call
            if self.ended:
                return
            if self.reply_task and not self.reply_task.done():
                self.reply_task.cancel()
            self.mood_task = asyncio.create_task(self.update_mood(text, counted))
            self.reply_task = asyncio.create_task(self.reply())
            self.turns += 1
            if self.turns % 4 == 0:
                asyncio.create_task(self.save_memory())

    # -- her mood ----------------------------------------------------------------------------------

    def last_line(self) -> str:
        """What she said last: helps the backup STT guess names and words."""
        return next((m["content"] for m in reversed(self.history) if m["role"] == "assistant"), "")

    def mood_label(self) -> str:
        return next(label for floor, label in MOOD_LABELS if self.mood >= floor)

    def band(self) -> tuple[str, str]:
        return next((how, dials) for floor, how, dials in self.p["bands"] if self.mood >= floor)

    async def send_mood(self, delta: int) -> None:
        await self.send_json({"type": "girl_mood", "value": self.mood, "label": self.mood_label(),
                              "why": self.mood_why, "delta": delta})

    async def move_mood(self, delta: int, why: str | None = None) -> None:
        before = self.mood
        self.mood = max(0, min(100, self.mood + delta))
        if why:
            self.mood_why = llm.clean(why)[:80]
        await self.send_mood(delta)
        if self.mood == 0 and not self.ended:
            if before > 15 or not self.last_chance_used:  # first time at the bottom: one last chance
                self.last_chance_used = True
                self.mood = 5
                self.mood_why = (self.mood_why + " (last chance)")[:80]
                await self.send_mood(0)
            else:
                await self.hang_up()
        elif self.mood >= UNLOCK_AT and not self.unlocked:
            self.unlocked = True
            self.pending_unlock = True  # reply() says the unlock line after its own sentences

    async def hang_up(self) -> None:
        self.ended = True
        if self.reply_task and not self.reply_task.done():
            self.reply_task.cancel()
        self.speaker.stop()
        played = await self.say_script(self.p["hangup"])
        await played  # the overlay shows once she's actually said it
        await self.send_json({"type": "hangup", "name": self.name})

    async def update_mood(self, said: str, counted: str | None = None) -> None:
        """A small side call: how did what you just said land on her? Moves her mood up or down.
        `counted`: his earlier words in this same turn, already rated (he paused, then went on)."""
        recent = [m for m in self.history[1:] if m["role"] != "system"][-6:]
        if counted is not None and recent and recent[-1]["role"] == "user":
            recent[-1] = {"role": "user", "content": counted}  # else the merged turn gets punished twice
        prompt = (f"{self.p['persona']}\n\nHer mood right now is {self.mood}/100 "
                  f"({self.mood_label()}). Recent call:\n"
                  + "\n".join(f"{m['role']}: {m['content']}" for m in recent)
                  + f"\n\nThe user just said: {said!r}\nRate how THAT message changes HER mood. Earlier messages are "
                  "already counted in her mood: don't punish them again (an apology for them is positive).\n"
                  f"{SEVERITY}\n"
                  f"For her specifically: {self.p['rubric']}.\n"
                  + ("He already betrayed her this call, so she doesn't trust him: sweet words barely work.\n"
                     if self.betrayed else "")
                  + "Reply with JSON only: "
                  '{"delta": int -50..20, "why": "a NEW short reason about what he JUST said, in her words, max 8 words, no swearing", '
                  '"grudge": "what hurt her, max 8 words, or null"}')
        try:
            r = await self.llm.chat.completions.create(
                model=llm.model(), **llm.extra(), messages=[{"role": "user", "content": prompt}], temperature=0.3,
                response_format={"type": "json_object"})
            out = json.loads(r.choices[0].message.content)
            if out.get("grudge"):
                self.grudges = (self.grudges + [str(out["grudge"])[:80]])[-3:]
            delta = max(-50, min(20, int(out.get("delta", 0))))
            if delta > 0 and self.betrayed:
                delta = max(1, delta // 2)  # trust is broken: it comes back slowly
            if delta <= -30:
                self.betrayed = True
            self.last_delta = delta
            await self.move_mood(delta, str(out.get("why") or ""))
        except Exception as e:
            await self.send_json({"type": "error", "message": f"mood update failed: {e}"})

    async def clock(self) -> None:
        """Mood drifts back to her baseline; long silence makes her poke you."""
        last_decay, poked = time.monotonic(), False
        while not self.ended:
            await asyncio.sleep(1)
            now = time.monotonic()
            busy = self.speaker.busy or (self.reply_task and not self.reply_task.done())
            if busy:
                self.last_heard = max(self.last_heard, now - 3)  # her talking doesn't count as your silence
            if now - last_decay >= DECAY_S:
                last_decay = now
                if self.mood != self.p["baseline"]:
                    self.mood += 1 if self.mood < self.p["baseline"] else -1
                    await self.send_mood(0)
            if now - self.last_heard < SILENCE_S:
                poked = False
            elif not poked and not busy:
                poked = True
                await self.move_mood(self.p["silence"], "you went silent on me")
                if not self.ended and self.history[-1]["role"] != "user":
                    self.history.append({"role": "user", "content": "(silence for 20 seconds)"})
                    self.reply_task = asyncio.create_task(self.reply())

    # -- the agent ---------------------------------------------------------------------------------

    async def reply(self) -> None:
        """LLM -> one sentence at a time -> the speaker (which does the TTS and the timing)."""
        started, said, words = time.monotonic(), [], 0
        # The mood update runs in parallel (it would add ~1 s here); she reacts to his words directly.
        if self.ended:
            return
        how, dials_hint = self.band()
        # a grudge stays on her mind while she's below her usual self; once he's made up for it, she lets it rest
        grudges = "; ".join(self.grudges) if self.grudges and self.mood < self.p["baseline"] + 5 else "none right now"
        messages = self.history + [{"role": "system", "content":
            f"Your mood right now: {self.mood}/100, {self.mood_label()} (because: {self.mood_why}). "
            f"At this mood you are: {how}. Favor these emotion tags: {dials_hint}. Your grudges: {grudges}. "
            "That mood is from BEFORE his last message: react to what he just said at full force. If he just "
            "confessed something like a date, a crush or another girl, it's a huge deal: you're devastated or "
            "furious, you press him for answers and don't let it go, in two or three SHORT plain sentences (hurt people "
            "get shorter, not eloquent), with tags that fit the hurt (sad, frustrated, skeptical), not the playful ones above. "
            "But if he's apologizing or reassuring you, that's not a confession: "
            + ("you believe him and soften. " if self.p.get("forgiving") else "you stay a bit skeptical and teasing, not angry. ")
            + ("He already betrayed you this call: you don't trust him and keep bringing it up. " if self.betrayed else "")
            + (("He made up for it and you've let it go: don't bring it up again unless he does something new. "
                if self.p.get("forgiving") else "You can tease him about it once, lightly, but you're not mad anymore. ")
               if self.grudges and self.mood >= self.p["baseline"] - 5 and not self.betrayed else "")
            + ("You're at your limit: make it clear this is his LAST chance before you hang up. "
               if self.mood <= 10 else "")
            + "If the last user turn is (silence...), you speak first and poke them about it. "
            + self.p["signature"] + " " + STYLE + " " + self.nudges()}]
        await self.send_json({"type": "thinking", "agent": self.name})
        self.tone = None  # picked from her first sentence
        try:
            async for text, dials in llm.sentences(self.llm, messages, self.emotions):
                if not said:
                    await self.send_json({"type": "llm_first", "ms": round((time.monotonic() - started) * 1000)})
                words += len(text.split())
                upset = self.mood < 35 or self.last_delta <= -15 or self.betrayed
                max_s = self.p.get("upset_sentences", 5) if upset else self.p.get("max_sentences", MAX_SENTENCES)
                max_w = self.p.get("upset_words", 75) if upset else self.p.get("max_words", MAX_WORDS)
                if self.size == "tiny":
                    max_s, max_w = 1, 8
                elif self.size == "normal" and not upset:
                    max_s, max_w = 2, 28
                if len(said) >= max_s or (said and words > max_w):
                    break  # the LLM ignores "be short" sometimes; a voice call can't wait
                if not said:
                    text = unecho(text, next((m["content"] for m in reversed(self.history) if m["role"] == "user"), ""))
                dials, pace = self.voice_for(dials)  # one intonation per reply, emotions as accents
                said.append(llm.tagged(text, dials))
                laugh = LAUGH.match(text)
                if laugh:  # "haha, stop" -> a real laugh, then the words in her tone
                    await self.speaker.say(self.name, self.voice, laugh.group(1), {"laugh_wow": 1.0}, pace)
                    rest = text[laugh.end():].strip()
                    if not any(ch.isalpha() for ch in rest):
                        continue
                    text = rest
                await self.speaker.say(self.name, self.voice, text, {**self.base, **dials}, pace, spoken(text))
            await self.speaker.end_turn(self.name)
            if self.mood_task and not self.mood_task.done():  # her words are queued; the mood that can cross
                await asyncio.wait({self.mood_task}, timeout=4)  # the unlock line usually lands right about now
            if self.pending_unlock and not self.ended:
                self.pending_unlock = False
                if said:  # her reply goes in the history before the unlock line
                    self.history.append({"role": "assistant", "content": " ".join(said)})
                    self.last_reply, said = re.sub(r"\[[^\]]*\]", "", " ".join(said)), []
                await self.speaker.event({"type": "unlock"})  # confetti as her line starts, not before
                await self.say_script(self.p["unlock"])
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await self.send_json({"type": "error", "message": f"LLM failed: {e}"})
        finally:
            await self.send_json({"type": "llm_done", "agent": self.name})
            # What it said (cut short if you barged in), with its tags, so the LLM keeps tagging.
            if said:
                self.history.append({"role": "assistant", "content": " ".join(said)})
                self.last_reply = re.sub(r"\[[^\]]*\]", "", " ".join(said))

    def nudges(self) -> str:
        """Small per-turn pushes so she doesn't fall into bot habits, and has a life of her own."""
        out = []
        upset = self.mood < 35 or self.last_delta <= -15 or self.betrayed
        last = self.last_reply.strip()
        said = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), "").lower()
        if last.endswith("?"):
            out.append("Don't end this reply with a question.")
        first = re.findall(r"[a-zA-Z']+", last)[:2]
        his = re.findall(r"[a-zA-Z']+", said)
        if his:
            out.append(f"Don't quote or echo his words back (no \"{his[0].capitalize()}?\", no \"Just '{' '.join(his[:2])}'?\"): "
                       "answer or react to it instead.")
        if first:
            out.append(f"Don't start this reply with \"{first[0]}\" (you just did).")
        if not upset:
            roll = random.random()
            if said.rstrip().endswith("?") and roll < 0.3:
                roll = 0.5  # he asked something: a real answer, not a one-word reaction
            self.size = "tiny" if roll < 0.3 else "story" if roll > 0.82 else "normal"
            out.append({"tiny": "This reply: TINY, 1 to 4 words, a quick reaction that really fits what he just said "
                                "(an 'aww', a 'noo', a 'mhm', a 'stoppp', a laugh, a 'wait, really?'), not a random phrase.",
                        "normal": "This reply: one or two SHORT sentences, under 20 words.",
                        "story": "This reply: a little story or rant, three or four short sentences."}[self.size])
        else:
            self.size = "normal"
        # sulking needs a reason: something hurt her and she's clearly below her usual self
        if 20 <= self.mood < self.p["baseline"] - 10 and self.grudges and not self.betrayed and self.last_delta > -15:
            out.append("You're in 'I'm fine' mode: cold short answers like 'I'm fine.', 'k.', 'sure.', "
                       "'whatever you want'. Make him guess what's wrong; only explain if he asks twice.")
        if self.mood >= 40 and not upset and random.random() < 0.25:
            out.append("After reacting to him, add one small specific thing from YOUR own day (Chloe, work, the cat, "
                       "the show), but only if it connects to what he said.")
        if self.mood >= 60 and self.last_delta >= 0 and not self.grudges and random.random() < 0.15 and self.p.get("quirks"):
            out.append("If the moment is light (skip it if he just said something serious), drop this question "
                       "somewhere: " + random.choice(self.p["quirks"]))
        return " ".join(out)

    def voice_for(self, dials: dict[str, float]) -> tuple[dict[str, float], float]:
        """One intonation per reply, emotions on top. The first sentence's emotion becomes the reply's
        TONE (same strength under every sentence); each later sentence adds its own emotion as a light
        ACCENT, but only from a neighbouring energy level, so there's never a whisper-to-shout jump.
        Pace is set once per reply too."""
        name = next(iter(dials), None)
        if self.tone is None:
            self.tone = name or self.band_emotion()
        level = ENERGY.get(self.tone, 1)
        out = {self.tone: TONE_GAIN} if self.tone else {}
        if name and name != self.tone and abs(ENERGY.get(name, 1) - level) <= 1:
            out[name] = ACCENT_GAIN
        elif name == self.tone and self.tone:
            out[self.tone] = TONE_GAIN + 0.1
        if self.mood >= 80 and self.tone in ("affectionate", "flirtatious") and "whisper" in self.emotions:
            out["whisper"] = 0.3  # intimate: a little breathy
        cap = self.p.get("gain_cap", 1.0)
        return {k: min(v, cap) for k, v in out.items()}, PACE[level]

    def band_emotion(self) -> str | None:
        name = self.band()[1].split(",")[0].strip().split(" ")[0]
        return name if name in self.emotions else None

    async def greeting(self, remembered: str) -> str:
        """First line of a call when she remembers the last one: one short line that brings it up."""
        try:
            r = await asyncio.wait_for(self.llm.chat.completions.create(
                model=llm.model(), **llm.extra(), temperature=0.9, messages=[
                    {"role": "system", "content": self.system},
                    {"role": "user", "content": "(He just called you. Say hi in ONE or TWO short sentences, in your "
                                                "mood, and bring up something specific from your previous calls.)"}]),
                timeout=4)
            line = (r.choices[0].message.content or "").strip()
            return line if any(ch.isalpha() for ch in line) else self.p["greeting"]
        except Exception:
            return self.p["greeting"]

    async def save_memory(self) -> None:
        if self.turns == 0:
            return
        try:
            self.memory = await memory.update(self.llm, llm.model(), self.key, self.memory, self.history, self.mood,
                                              self.memory_epoch)
        except Exception as e:
            log.warning(f"memory not saved: {e}")

    async def say_script(self, script: str) -> asyncio.Future:
        """Say a fixed line, tags and all, without asking the LLM."""
        tagger = llm.Tagger(self.emotions)
        for text, dials in tagger.feed(script) + tagger.flush():
            await self.speaker.say(self.name, self.voice, text, {**self.base, **dials})
        done = await self.speaker.end_turn(self.name)
        self.history.append({"role": "assistant", "content": script})
        return done

    async def close(self) -> None:
        self.ended = True  # stop first: a reply or a poke must not keep using the LLM and TTS while we save
        tasks = [t for t in (getattr(self, n, None) for n in ("clock_task", "mood_task", "reply_task")) if t]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=1)  # a cut reply lands in the history first
        if hasattr(self, "ears"):
            await self.ears.close()
        if getattr(self, "turns", 0):
            try:
                await asyncio.wait_for(self.save_memory(), timeout=10)  # remember this call next time
            except Exception:
                pass


if __name__ == "__main__":
    import threading

    def warm() -> None:  # load the backup STT models in the background, so the first call isn't slow
        try:
            from kit import whisper_stt
            whisper_stt.warm_up()
        except Exception:
            pass

    threading.Thread(target=warm, daemon=True).start()
    serve(VoiceAgent, page="voice-agent", port=7860)
