# AI Girlfriend: demo script (~2 min)

Speak each line, then pause about a second: the pause is how it knows you finished.
Wait for her to finish before the next line (the mic is muted while she talks).

## 0:00 Hook (say to judges)
"Every voice assistant sounds the same: polite, flat, always in a good mood. We built AI Girlfriend, a voice
companion with her own feelings. She has a mood, she remembers what you said, and her voice
actually acts it out, using Deepgram steering."

## 0:15 How it works (say, point at the screen)
"There are two girls. Nice Nicky is sweet, Freaky Nicky is toxic. Each has a hidden mood from 0 to 100,
these hearts. Every time I talk, a second model decides how my words land on *her*, given her
personality. Then she answers in that mood, and every sentence gets an emotion tag, sarcastic,
whisper, laughing, that Deepgram steering turns into the actual voice."

## 0:35 Act 1: Freaky Nicky (pick 😈 Freaky Nicky, tap the mic)
She opens with a creepy whisper. Then say:

1. "You look great today."
   to judges: "She hates compliments, but watch the hearts: they go up anyway."
2. "I was hanging out with Emma earlier."
   to judges: "Another girl." (jealousy, hearts drop, face shakes, 💢)
3. "Kidding, I made Emma up. I just wanted to call you."
   to judges: "She calms down, but Emma is now a grudge. She'll bring it up later."
4. "Honestly, you're boring."
   to judges: "Remember how she reacts to this one."

## 1:10 Silence (say nothing for 20 seconds)
to judges, quietly: "If I ignore her, she doesn't wait politely."
She pokes you first and her mood drops.

## 1:25 Act 2: Nice Nicky (tap the mic to hang up, pick 🌸 Nice Nicky, tap the mic)
1. "Honestly, you're boring."
   to judges: "Same words. Freaky Nicky fired back. Nice Nicky goes quiet and sad. Same model,
   same voice tech, a completely different person."
2. "Sorry, I didn't mean it. You're my favorite person to talk to."
   to judges: "She forgives me, but she'll remember it."

## 1:50 Close (say)
"Mood, memory, and a voice that acts. Push Freaky Nicky to zero and she hangs up on you.
Get Nice Nicky to 95 and she tells you a secret. The voices are Deepgram steering, the brain is
Gemini. Thanks!"

(If the Deepgram key works and the mic runs on Flux, add: "and speech recognition is Deepgram Flux.")

## Extra shows, if there's time
- Hang-up: with Freaky Nicky say "You're boring and annoying.", "I'd rather talk to Emma.",
  "You're the worst, nobody likes you." She says "Don't call me" and the 📵 screen appears.
- Secret + confetti: a fresh call with Nice Nicky (she starts around 60), then
  "You're honestly the sweetest person I know.", "I made you a playlist because you always cheer me up.",
  "I told my mom about you, she wants to meet you.", "You're my favorite person to talk to.",
  "I'd fly across the world just to hear you laugh."

## If something breaks
- No sound: click the page once; Chrome needs a click before audio.
- "Couldn't reach the server": reload with Ctrl+Shift+R, or open http://127.0.0.1:7860 in an incognito window.
- It doesn't hear you: check Settings → Sound → Input volume (around 80%), speak closer, pause after each line.
- Typing always works: the keyboard button next to the mic.
