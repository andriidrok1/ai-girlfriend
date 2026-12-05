# Moody: demo script (~2 min)

## 0:00 Hook (say)
"Every voice assistant sounds the same: polite, flat, always in a good mood. We built Moody, a voice
companion with her own feelings. She has a mood, she remembers what you said, and the voice
actually acts it out, using Deepgram steering."

## 0:15 How it works (say, point at the screen)
"Pick a girl. Nice Nicky is kind, Freaky Nicky is toxic. Each has a hidden mood from 0 to 100, these hearts.
Every time I talk, a second LLM call decides how my words land on *her*, given her personality.
Then she answers in that mood, and every sentence gets an emotion tag, sarcastic, whisper,
laughing, that steering turns into the actual voice."

## 0:35 Freaky Nicky (pick 😈 Freaky Nicky, start the call)
She greets you in a creepy whisper. Then type:

1. `You look great today.`
   say: "A compliment. She hates it, but watch the hearts go up."
2. `I was hanging out with Emma earlier.`
   say: "Now I mention another girl." (jealousy, hearts drop, face shakes)
3. `Kidding, I made Emma up. I just wanted to call you.`
   say: "She's still mad, but she remembers Emma. That's a grudge, it stays in her memory."
4. `I also talk to my plants. Mine is named Kevin and he hates me.`
   say: "Freaky Nicky likes weird. Matching her energy is the fastest way up."

## 1:10 Silence (stop typing for 20 seconds)
say: "If I ignore her, she doesn't wait politely. She pokes me, and her mood drops."

## 1:25 Nice Nicky, same words, different girl (hang up, pick 🌸 Nice Nicky, call)
Type `Honestly you're boring.`
say: "Same insult. Freaky Nicky fights back louder. Nice Nicky gets quiet and sad. Same model, same voice tech,
completely different person."

Then type `Sorry, I didn't mean it. You're my favorite person to talk to.` and a couple more sweet
lines until the hearts fill up: at 95 she whispers a secret and the confetti drops.

## 1:50 Close (say)
"Mood, memory, and a voice that acts. Push Freaky Nicky to zero and she hangs up on you.
Built in 45 minutes on Deepgram Flux, Gemini, and steering TTS. Thanks!"

## If something breaks
- No sound: click the page once; Chrome needs a click before audio.
- "Couldn't reach the server": reload with Ctrl+Shift+R.
- Want the hang-up live: with Freaky Nicky type `You're boring and annoying.`, `I'd rather talk to Emma.`,
  `You're the worst, nobody likes you.`
