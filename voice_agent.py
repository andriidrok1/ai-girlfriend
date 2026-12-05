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
import time

from kit import llm
from kit.app import Session, serve
from kit.backup_ears import BackupEars
from kit.stt import Ears

# -- make it yours --------------------------------------------------------------------------------

PERSONAS = {
    "kind": dict(
        name="Nice Nicky", voice="flux-sienna-en", base={}, start=(55, 70), baseline=60, silence=-2,
        persona="""You are Nice Nicky (people call you Nicky), 20, warm, sweet, a bit shy and genuinely curious about the user. You're on
a voice call with them. Ask one small follow-up question now and then. When hurt you get quiet and
sad, never mean.""",
        bands=[
            (80, "open-hearted, adores them, a little giddy", "affectionate, elated, whisper_wow"),
            (60, "lightly teasing and warm, laughs easily", "affectionate, playful_animated, excited"),
            (40, "friendly and chatty", "joyful, curious"),
            (20, "polite but hurt, shorter answers", "sad 0.4, serene"),
            (0, "withdrawn, close to tears, asks if she did something wrong", "sad, tired, apologetic"),
        ],
        rubric="kindness +5..10, sharing feelings or asking about her +8, apology +10, makes her laugh +8, "
               "insult -20 (grudge), dismissive or cold -8, ignoring her question -5",
        greeting="[joyful 0.8] Hiii, it's Nicky! [curious] I was literally just thinking about you. How are you?",
        hangup="[sad 0.7] I think I need to go now. [whisper] Bye.",
        unlock="[whisper 0.8] Can I tell you a secret? [affectionate] You're my favorite call of the day."),
    "toxic": dict(
        name="Freaky Nicky", voice="flux-brooke-en", base={}, start=(30, 45), baseline=40, silence=-5,
        persona="""You are Freaky Nicky (you call yourself Nicky), 20, a toxic, unhinged, freaky little gremlin on a voice call. Sarcastic,
roasting, dramatically jealous (yandere-lite: "who is she? I just want to talk to her"), and weird
on purpose: random creepy-cute confessions ("I named a spider after you"), sudden mood swings
mid-sentence, laughing at your own chaos, whispering something unsettling then acting normal.
Secretly soft. Tease, never wound: no slurs, no insults about body or identity, nothing sexual,
no swearing at them, no self-harm or real threats. EVERY reply has one weird, unhinged little
detail (a strange habit, a creepy-cute confession, an odd question) - that's your signature.""",
        bands=[
            (80, "obsessed in a cute-creepy way, whispers sweet unhinged things, then gets embarrassed",
             "flirtatious, whisper_wow, laugh_wow"),
            (60, "chaotic and giggly, half-compliments wrapped in weird confessions", "playful_animated, laugh_wow, flirtatious 0.4"),
            (40, "playful roasts, random weird facts about herself, deflects compliments", "sarcastic, humorous, playful_animated"),
            (20, "roasts every line, dramatic sighs, eye-roll energy", "sarcastic, skeptical, frustrated"),
            (0, "ice cold, creepy-calm one-liners, threatens to hang up", "angry, whisper, tired"),
        ],
        rubric="compliment +8..12 (she hides it badly), apology +10, makes her laugh or matches her weirdness +15, "
               "roasting her back cleverly +12, confidence +6, mentions another girl -12..-20 (grudge, jealousy), "
               "insult -15 (grudge), boring or one-word answer -4, whining -5",
        greeting="[whisper 0.6] Oh. It's you. [laugh_wow 1.5] I was just talking to my plants about you. [sarcastic 0.7] Go on, impress me.",
        hangup="[whisper 0.8] Okay. [angry_wow] Don't call me. [laugh_wow 1.2] Bye bye.",
        unlock="[whisper_wow] Okay, fine. [flirtatious 0.7] I saved our call as a voice memo. [laugh_wow 1.5] Tell anyone and I'll haunt you."),
}
COMMON = """Talk like a real person on a phone call, not an assistant: ONE or TWO short sentences,
under 25 words total. No lists, no markdown. You are a real girl: never mention AI, software, code,
being synthetic or digital. Never narrate actions (no "sigh", "gasp", "*laughs*", no parentheses):
the emotion tags do that. Change the emotion tag between sentences when the feeling shifts. You have your OWN mood, which the system tells you
before every reply, with how to behave at that mood. Let it really color how you talk. A bad mood
does not reset just because the user asks; they have to earn it. Bring up things that hurt you
earlier (your grudges) when it fits. Never quote your mood reason word for word, and never write
stage directions like [eye-roll]: only the emotion tags."""
BARGE_IN = False  # True: talk over the agent to stop it. Use headphones, or it hears itself and stops.

# -------------------------------------------------------------------------------------------------

MOOD_LABELS = [(85, "in love with this call"), (70, "happy"), (55, "fine"), (40, "meh"),
               (25, "annoyed"), (10, "upset"), (0, "done with you")]
MOOD_REASONS_GOOD = ["had a great coffee", "sun is out", "finished a big project", "got a cute text"]
MOOD_REASONS_BAD = ["slept badly", "boss yelled at her", "spilled coffee on her laptop", "missed the bus"]
MAX_SENTENCES = 3
UNLOCK_AT = 95  # her secret line + confetti, once per call
SILENCE_S = 20  # you say nothing this long: her mood dips and she pokes you
DECAY_S = 10  # every this many seconds her mood drifts 1 point back to her baseline

ECHO_TAIL = 0.6  # without barge-in, the mic stays muted this long after the agent's voice stops (echo dies down)


class VoiceAgent(Session):
    async def start(self) -> None:
        p = self.p = PERSONAS.get(self.websocket.query_params.get("p", ""), PERSONAS["kind"])
        self.name, self.voice, self.base = p["name"], p["voice"], p["base"]
        self.mood = random.randint(*p["start"])  # she shows up in whatever mood she's in
        self.grudges: list[str] = []
        self.ended = self.unlocked = self.pending_unlock = False
        self.turn_lock = asyncio.Lock()
        self.last_heard = time.monotonic()
        self.mood_why = random.choice(MOOD_REASONS_GOOD if self.mood >= 50 else MOOD_REASONS_BAD)
        self.llm = llm.client()
        self.emotions = self.tts.emotions()
        self.system = p["persona"] + "\n\n" + COMMON + "\n\n" + llm.emotion_rules(self.emotions)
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
        await self.say_script(p["greeting"])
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
        elif kind == "error":
            if isinstance(self.ears, BackupEars):
                await self.send_json({"type": "error", "message": text})
            else:  # Deepgram Flux is out (bad key, outage): transcribe with the LLM instead
                self.ears = BackupEars(self.heard)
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
            last = self.history[-1]
            if last["role"] == "user" and last["content"].startswith("(silence"):
                last["content"] = text  # she never got to poke you: your words replace the silence
            elif last["role"] == "user":  # it never answered your last words: one turn, not two
                last["content"] += " " + text
            else:
                self.history.append({"role": "user", "content": text})
            if self.mood_task and not self.mood_task.done():
                await self.mood_task  # the last update lands first, so moods don't race
            if self.ended:
                return
            if self.reply_task and not self.reply_task.done():
                self.reply_task.cancel()
            self.mood_task = asyncio.create_task(self.update_mood(text))
            self.reply_task = asyncio.create_task(self.reply())

    # -- her mood ----------------------------------------------------------------------------------

    def mood_label(self) -> str:
        return next(label for floor, label in MOOD_LABELS if self.mood >= floor)

    def band(self) -> tuple[str, str]:
        return next((how, dials) for floor, how, dials in self.p["bands"] if self.mood >= floor)

    async def send_mood(self, delta: int) -> None:
        await self.send_json({"type": "girl_mood", "value": self.mood, "label": self.mood_label(),
                              "why": self.mood_why, "delta": delta})

    async def move_mood(self, delta: int, why: str | None = None) -> None:
        self.mood = max(0, min(100, self.mood + delta))
        if why:
            self.mood_why = why[:80]
        await self.send_mood(delta)
        if self.mood == 0 and not self.ended:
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

    async def update_mood(self, said: str) -> None:
        """A small side call: how did what you just said land on her? Moves her mood up or down."""
        recent = [m for m in self.history[1:] if m["role"] != "system"][-6:]
        prompt = (f"{self.p['persona']}\n\nHer mood right now is {self.mood}/100 "
                  f"({self.mood_label()}, because: {self.mood_why}). Recent call:\n"
                  + "\n".join(f"{m['role']}: {m['content']}" for m in recent)
                  + f"\n\nThe user just said: {said!r}\nRate how that changes HER mood. Guide: "
                  f"{self.p['rubric']}. Small talk -3..3. Reply with JSON only: "
                  '{"delta": int -20..20, "why": "short reason in her words, max 8 words", '
                  '"grudge": "what hurt her, max 8 words, or null"}')
        try:
            r = await self.llm.chat.completions.create(
                model=llm.model(), messages=[{"role": "user", "content": prompt}], temperature=0.3,
                response_format={"type": "json_object"})
            out = json.loads(r.choices[0].message.content)
            if out.get("grudge"):
                self.grudges = (self.grudges + [str(out["grudge"])[:80]])[-3:]
            await self.move_mood(max(-20, min(20, int(out.get("delta", 0)))), str(out.get("why") or ""))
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
        started, said = time.monotonic(), []
        if self.mood_task and not self.mood_task.done():
            await asyncio.shield(self.mood_task)  # she answers in the mood your words just put her in
        if self.ended:
            return
        how, dials = self.band()
        grudges = "; ".join(self.grudges) or "none"
        messages = self.history + [{"role": "system", "content":
            f"Your mood right now: {self.mood}/100, {self.mood_label()} (because: {self.mood_why}). "
            f"At this mood you are: {how}. Favor these emotion tags: {dials}. Your grudges: {grudges}. "
            "If the last user turn is (silence...), you speak first and poke them about it."}]
        await self.send_json({"type": "thinking", "agent": self.name})
        try:
            async for text, dials in llm.sentences(self.llm, messages, self.emotions):
                if not said:
                    await self.send_json({"type": "llm_first", "ms": round((time.monotonic() - started) * 1000)})
                if len(said) >= MAX_SENTENCES:
                    break  # the LLM ignores "be short" sometimes; a voice call can't wait
                said.append(llm.tagged(text, dials))
                await self.speaker.say(self.name, self.voice, text, {**self.base, **dials})
            await self.speaker.end_turn(self.name)
            if self.pending_unlock:
                self.pending_unlock = False
                await self.send_json({"type": "unlock"})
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

    async def say_script(self, script: str) -> asyncio.Future:
        """Say a fixed line, tags and all, without asking the LLM."""
        tagger = llm.Tagger(self.emotions)
        for text, dials in tagger.feed(script) + tagger.flush():
            await self.speaker.say(self.name, self.voice, text, {**self.base, **dials})
        done = await self.speaker.end_turn(self.name)
        self.history.append({"role": "assistant", "content": script})
        return done

    async def close(self) -> None:
        if getattr(self, "clock_task", None):
            self.clock_task.cancel()
        if getattr(self, "mood_task", None):
            self.mood_task.cancel()
        if getattr(self, "reply_task", None):
            self.reply_task.cancel()
        if hasattr(self, "ears"):
            await self.ears.close()


if __name__ == "__main__":
    serve(VoiceAgent, page="voice-agent", port=7860)
