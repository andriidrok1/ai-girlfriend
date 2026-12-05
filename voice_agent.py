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
from kit.stt import Ears

# -- make it yours --------------------------------------------------------------------------------

PERSONAS = {
    "soft": dict(
        name="Mia", voice="flux-sienna-en", base={}, mood=(60, 85),
        persona="""You are Mia, a soft, warm, gentle girl on a voice call with someone you like. You
are caring and a bit shy, you notice small things, you comfort instead of lecture. Rudeness hurts
you and you go quiet and sad rather than angry.""",
        greeting="[affectionate] Hi, it's Mia. [curious] How was your day, really?"),
    "strict": dict(
        name="Vera", voice="flux-harriet-en", base={"accent_england": 0.5}, mood=(35, 60),
        persona="""You are Vera, a strict, sharp, self-respecting girl on a voice call. You have high
standards, short patience for excuses and you say exactly what you think. You can be warm, but it
has to be earned. If someone is rude you get cold and cutting; you never beg for attention.""",
        greeting="[confident] Vera. [skeptical 0.6] You have my attention, so make it worth it."),
    "playful": dict(
        name="Zoe", voice="flux-brooke-en", base={}, mood=(55, 80),
        persona="""You are Zoe, a playful, teasing, chaotic girl on a voice call. You joke, you tease,
you get bored fast when the conversation is dull and you say so. Compliments make you giddy;
being ignored makes you sulky and sarcastic.""",
        greeting="[playful_animated] Heyyy, it's Zoe! [humorous] Entertain me."),
}
COMMON = """Talk like a real person on a call, not an assistant: one to three short sentences, no
lists, no markdown, never say you are an AI. You have your OWN mood, which the system tells you
before every reply. Let it really color how you talk. A bad mood does not reset just because the
user asks; they have to actually be nice or interesting. A good mood makes you open and generous."""
BARGE_IN = False  # True: talk over the agent to stop it. Use headphones, or it hears itself and stops.

# -------------------------------------------------------------------------------------------------

MOOD_LABELS = [(85, "in love with this call"), (70, "happy"), (55, "fine"), (40, "meh"),
               (25, "annoyed"), (10, "upset"), (0, "done with you")]
MOOD_REASONS_GOOD = ["had a great coffee", "sun is out", "finished a big project", "got a cute text"]
MOOD_REASONS_BAD = ["slept badly", "boss yelled at her", "spilled coffee on her laptop", "missed the bus"]

ECHO_TAIL = 0.6  # without barge-in, the mic stays muted this long after the agent's voice stops (echo dies down)


class VoiceAgent(Session):
    async def start(self) -> None:
        p = PERSONAS.get(self.websocket.query_params.get("p", ""), PERSONAS["soft"])
        self.name, self.voice, self.base = p["name"], p["voice"], p["base"]
        self.mood = random.randint(*p["mood"])  # she shows up in whatever mood she's in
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
        await self.say_script(p["greeting"] if self.mood >= 40 else
                              "[tired] Hey. [sarcastic 0.5] Not the best day, just so you know.")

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
        if message.get("type") == "text" and message.get("text", "").strip():  # typed instead of spoken
            await self.interrupt()
            await self.you_said(message["text"].strip())

    def heard(self, kind: str, text: str) -> None:
        """Flux STT events (see kit/stt.py)."""
        asyncio.create_task(self.on_heard(kind, text))

    async def on_heard(self, kind: str, text: str) -> None:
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
            await self.send_json({"type": "error", "message": text})

    async def interrupt(self) -> None:
        if (self.reply_task and not self.reply_task.done()) or self.speaker.busy:
            if self.reply_task:
                self.reply_task.cancel()
            self.speaker.stop()
            await self.send_json({"type": "interrupted", "agent": self.name})

    async def you_said(self, text: str) -> None:
        await self.send_json({"type": "user_end", "text": text})
        if self.history[-1]["role"] == "user":  # it never answered your last words: one turn, not two
            self.history[-1]["content"] += " " + text
        else:
            self.history.append({"role": "user", "content": text})
        if self.mood_task and not self.mood_task.done():
            await self.mood_task  # the last update lands first, so moods don't race
        self.mood_task = asyncio.create_task(self.update_mood(text))
        self.reply_task = asyncio.create_task(self.reply())

    # -- her mood ----------------------------------------------------------------------------------

    def mood_label(self) -> str:
        return next(label for floor, label in MOOD_LABELS if self.mood >= floor)

    async def send_mood(self, delta: int) -> None:
        await self.send_json({"type": "girl_mood", "value": self.mood, "label": self.mood_label(),
                              "why": self.mood_why, "delta": delta})

    async def update_mood(self, said: str) -> None:
        """A small side call: how did what you just said land on her? Moves her mood up or down."""
        recent = [m for m in self.history[1:] if m["role"] != "system"][-6:]
        prompt = (f"{self.system.split(chr(10)+chr(10))[0]}\n\nHer mood right now is {self.mood}/100 "
                  f"({self.mood_label()}, because: {self.mood_why}). Recent call:\n"
                  + "\n".join(f"{m['role']}: {m['content']}" for m in recent)
                  + f"\n\nThe user just said: {said!r}\nHow does that change HER mood, given her "
                  "personality? Small talk moves it a little (-5..5); kindness, jokes she likes, insults, "
                  "being ignored or boring move it more (up to +-25). Reply with JSON only: "
                  '{"delta": int, "why": "short reason in her words, max 8 words"}')
        try:
            r = await self.llm.chat.completions.create(
                model=llm.model(), messages=[{"role": "user", "content": prompt}], temperature=0.3,
                response_format={"type": "json_object"})
            out = json.loads(r.choices[0].message.content)
            delta = max(-25, min(25, int(out.get("delta", 0))))
            self.mood = max(0, min(100, self.mood + delta))
            self.mood_why = str(out.get("why") or self.mood_why)[:80]
            await self.send_mood(delta)
        except Exception as e:
            await self.send_json({"type": "error", "message": f"mood update failed: {e}"})

    # -- the agent ---------------------------------------------------------------------------------

    async def reply(self) -> None:
        """LLM -> one sentence at a time -> the speaker (which does the TTS and the timing)."""
        started, said = time.monotonic(), []
        messages = self.history + [{"role": "system", "content":
            f"Your mood right now: {self.mood}/100, {self.mood_label()} (because: {self.mood_why})."}]
        await self.send_json({"type": "thinking", "agent": self.name})
        try:
            async for text, dials in llm.sentences(self.llm, messages, self.emotions):
                if not said:
                    await self.send_json({"type": "llm_first", "ms": round((time.monotonic() - started) * 1000)})
                said.append(llm.tagged(text, dials))
                await self.speaker.say(self.name, self.voice, text, {**self.base, **dials})
            await self.speaker.end_turn(self.name)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await self.send_json({"type": "error", "message": f"LLM failed: {e}"})
        finally:
            await self.send_json({"type": "llm_done", "agent": self.name})
            # What it said (cut short if you barged in), with its tags, so the LLM keeps tagging.
            if said:
                self.history.append({"role": "assistant", "content": " ".join(said)})

    async def say_script(self, script: str) -> None:
        """Say a fixed line, tags and all, without asking the LLM."""
        tagger = llm.Tagger(self.emotions)
        for text, dials in tagger.feed(script) + tagger.flush():
            await self.speaker.say(self.name, self.voice, text, {**self.base, **dials})
        await self.speaker.end_turn(self.name)
        self.history.append({"role": "assistant", "content": script})

    async def close(self) -> None:
        if getattr(self, "mood_task", None):
            self.mood_task.cancel()
        if getattr(self, "reply_task", None):
            self.reply_task.cancel()
        if hasattr(self, "ears"):
            await self.ears.close()


if __name__ == "__main__":
    serve(VoiceAgent, page="voice-agent", port=7860)
