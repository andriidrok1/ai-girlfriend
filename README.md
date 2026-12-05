# AI Girlfriend 💖

**A voice girlfriend with a real mood.** You call her, you talk, she talks back out loud, and how she
sounds depends on what you just said. Tell her you went on a date with someone else and you'll hear it.

<p align="center"><img src="docs/hero.png" alt="Nice Nicky and Freaky Nicky mid-call" width="860"></p>

Built in one evening at the Deepgram intern event (Dec 4, 2026) on top of Deepgram's
[agent-to-agent-basic](https://github.com/deepgram/agent-to-agent-basic) starter. The voice is
Deepgram **steering TTS**: every sentence is spoken with an emotion.

## Two girls

| | 🌸 **Nice Nicky** | 😈 **Freaky Nicky** |
| --- | --- | --- |
| Vibe | sweet, a bit shy, misses you | teasing, a little weird, smirks a lot |
| Jealousy | quiet: "Oh. Who's Kennedy?" | pouty: "Kennedy sounds like a lamp brand" |
| When hurt | heartbroken, short, sad | deadpan, interrogating, cold |
| Her life | psych major, barista, cat Mochi | art student, vintage shop, hairless cat Gerald |
| Sounds like | "Stoppp, I'm serious!" | "I organized my socks by how much I dislike them." |

## What makes her feel alive

- **A mood from 0 to 100** (the hearts). After everything you say, a second model scores how it
  lands on *her*: small talk moves it a little, "I went on a date with Kennedy" drops it by 40 or more.
- **Trust and grudges.** After a betrayal, sweet words only count half for the rest of the call, and
  she brings it up again. At 0 she gives you one last chance. Blow it and she hangs up 📵.
  Get her to 95 and she tells you a secret 🎉.
- **She remembers you.** Facts, grudges and plans are saved between calls, so the next call can open
  with "so are we still doing pizza?". One click makes her forget.
- **She talks like a person.** Short replies, sometimes one word, sometimes a little story about her
  day. "..." becomes a real pause in her voice and "haha" becomes a real laugh. If she's sulking, you
  get "I'm fine." and have to guess why.
- **One voice per reply.** Each reply gets one steering tone under every sentence, and each sentence
  adds its own emotion on top, so she doesn't jump from a whisper to a shout halfway through.
- **A mic that waits for you.** Deepgram Flux handles speech recognition. If it's unavailable, a local
  backup takes over: Silero VAD hears speech, Smart Turn hears whether you've *finished* (so a pause
  mid-sentence doesn't cut you off), and Whisper writes it down. Live captions either way.

## How it works

```mermaid
flowchart LR
    you(("🎙️ you")) -->|audio| stt["Deepgram Flux STT<br/>(backup: Silero VAD + Smart Turn + Whisper)"]
    stt -->|text| mood["mood scorer<br/>severity, trust, grudges"]
    stt -->|text| llm["Gemini<br/>persona + mood + memory"]
    mood -. "mood 0-100" .-> llm
    llm -->|"[sad 0.5] Wait. Who's Kennedy?"| tts["Deepgram steering TTS<br/>tone + emotion per sentence"]
    tts -->|voice| you
    llm <-->|between calls| mem[("memory")]
```

## Run it

You need Python 3.12+, Chrome, and three keys: a [Deepgram](https://console.deepgram.com) key, an LLM
key ([Google AI Studio](https://aistudio.google.com), free), and a steering token for the TTS voice.

```bash
cp .env.example .env     # paste your keys
uv sync                  # or: pip install -r requirements.txt
uv run voice_agent.py    # then open http://localhost:7860 in Chrome
```

Pick a girl, tap the mic and talk. Headphones help. The keyboard button lets you type instead.
The first start downloads the small backup speech models (about 250 MB).

### Things to say

- "Hey babe, I just got back from the gym."
- "Kennedy from my class says hi." Then: "She's just a friend, relax."
- "I went on a date with Kennedy." Then: "I'm kidding, I made her up."
- "Would you still love me if I was a worm?"

## Files

```
voice_agent.py        the girls: personas, mood, trust, memory, how a reply is voiced
kit/llm.py            streams the LLM, splits sentences, reads emotion tags, cleans stage directions
kit/tts.py            Deepgram steering TTS (pace, [[pause]] markup), plain Flux TTS fallback
kit/stt.py            Deepgram Flux speech recognition
kit/backup_ears.py    backup mic: Silero VAD + Smart Turn + Whisper, live captions
kit/memory.py         what she remembers between calls (memory/*.json, git-ignored)
web/voice-agent/      the page: emoji face, heart meter, bubbles, confetti
STEERING.md           how Deepgram steering works (from the starter)
DEMO.md               a two-minute demo script
```

## Credits

- [deepgram/agent-to-agent-basic](https://github.com/deepgram/agent-to-agent-basic): the starter this grew from (Flux STT, steering TTS client, page, plumbing)
- [Silero VAD](https://github.com/snakers4/silero-vad) (MIT), [Pipecat Smart Turn v3](https://huggingface.co/pipecat-ai/smart-turn-v3) (BSD-2), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT)
- [Noto animated emoji](https://googlefonts.github.io/noto-emoji-animation/) (CC BY 4.0), [canvas-confetti](https://github.com/catdad/canvas-confetti) (ISC), [Fredoka](https://fonts.google.com/specimen/Fredoka) (OFL)

Made by [Andrii Drok](https://github.com/andriidrok1).
