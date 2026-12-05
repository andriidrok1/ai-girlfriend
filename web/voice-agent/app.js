// The voice agent page. Every event from the server (voice_agent.py, kit/speaker.py) lights
// something up: the pipeline node doing the work, the orb, the mood chip, the ribbon.

import * as audio from '../shared/audio.js'
import { Orb } from '../shared/orb.js'
import { mood, NEUTRAL } from '../shared/look.js'
import { $, icon, Pipeline, Ribbon, moodChip, dialChips, showStatus, toast } from '../shared/ui.js'

const USER_COLOR = '#cfe3ff'
const state = { live: false, typing: false, bargeIn: false, speaking: false, name: 'Agent', heardAt: 0, waitingFirstWord: false, browserMic: false, quietUntil: 0 }
const talkHint = () => (state.bargeIn ? 'just talk · interrupt any time' : `just talk · let ${state.name} finish`)

const orb = new Orb($('#orb'), () => (state.speaking ? audio.voiceLevel() : audio.micLevel()))
const pipe = new Pipeline($('#pipe'), [
    { id: 'ear', icon: 'ear', label: 'Flux STT' },
    { id: 'brain', icon: 'brain', label: 'LLM' },
    { id: 'steer', icon: 'steer', label: 'Steering TTS' },
    { id: 'voice', icon: 'voice', label: 'Playback' },
])
let ribbon // made once we know the agent's name

$('#call').innerHTML = icon('mic')
$('#kbd').innerHTML = icon('keyboard')
$('#typing button').innerHTML = icon('send')
moodChip($('#mood'), NEUTRAL)

// -- pick her --------------------------------------------------------------------------------------------
const picked = () => new URLSearchParams(location.search).get('p') || 'kind'
const markPicked = () => document.querySelectorAll('#picker button').forEach((b) => b.classList.toggle('on', b.dataset.p === picked()))
document.querySelectorAll('#picker button').forEach((b) => (b.onclick = () => {
    if (state.live) return
    history.replaceState(null, '', `?p=${b.dataset.p}`)
    markPicked()
}))
markPicked()

// -- cute bits ---------------------------------------------------------------------------------------------
const FACES = {
    kind: [[80, '1f970'], [60, '1f60a'], [40, '1f642'], [20, '1f622'], [0, '1f62d']],
    toxic: [[80, '1f60f'], [60, '1f608'], [40, '1f644'], [20, '1f624'], [0, '1f621']],
}
const girl = () => (picked() === 'toxic' ? 'toxic' : 'kind')
function setFace(mood) {
    const cp = FACES[girl()].find(([t]) => mood >= t)[1]
    const face = $('#face'), src = `https://fonts.gstatic.com/s/e/notoemoji/latest/${cp}/512.webp`
    if (face.src !== src) { face.src = src; face.classList.remove('pop'); void face.offsetWidth; face.classList.add('pop') }
}
function burst(chars) {
    for (let i = 0; i < 7; i++) {
        const s = document.createElement('span')
        s.className = 'floaty'
        s.textContent = chars[i % chars.length]
        s.style.left = 35 + Math.random() * 30 + '%'
        s.style.animationDelay = i * 80 + 'ms'
        document.body.append(s)
        setTimeout(() => s.remove(), 1800)
    }
}
function applyGirl() { if (state.live) return; document.body.dataset.girl = girl(); setFace(girl() === 'toxic' ? 35 : 65) }
document.querySelectorAll('#picker button').forEach((b) => b.addEventListener('click', applyGirl))
// "make her forget": the next call opens with ?fresh=1, which wipes her memory of past calls
$('#forget').onclick = (e) => {
    e.preventDefault()
    if (state.live) return
    history.replaceState(null, '', `?p=${picked()}&fresh=1`)
    toast(`${picked() === 'toxic' ? 'Freaky' : 'Nice'} Nicky will forget your past calls 🧠`, 'info')
}
applyGirl()

// -- the call ----------------------------------------------------------------------------------------

$('#call').onclick = async () => {
    if (state.live) return hangUp()
    $('#call').classList.remove('idle')
    let typing = false
    try {
        await audio.connect({ withMic: true })
    } catch (e) {
        audio.disconnect()
        if (!['NotAllowedError', 'NotFoundError'].includes(e.name)) {
            $('#call').classList.add('idle')
            return toast(e.message)
        }
        typing = true // no mic: you can still type
        try { await audio.connect({ withMic: false }) } catch (e2) { $('#call').classList.add('idle'); return toast(e2.message) }
        toast('No microphone, so type instead.', 'info')
    }
    state.live = true
    $('#picker').classList.add('locked')
    state.typing = typing
    $('#call').classList.add('live')
    $('#call').innerHTML = icon('stop')
    $('#kbd').disabled = false
    $('#hint').textContent = typing ? 'type below · press enter' : talkHint()
    orb.mode = 'listening'
    if (typing) $('#kbd').click()
}

// -- fallback mic: Chrome's own speech recognition, used only when Deepgram STT is down -----------------
let rec = null
function browserMic() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition
    if (!SR) return false
    state.browserMic = true
    rec = new SR()
    rec.lang = 'en-US'
    rec.continuous = true
    rec.interimResults = true
    rec.onresult = (e) => {
        if (state.speaking || performance.now() < state.quietUntil) return // that's her voice from the speakers
        for (let i = e.resultIndex; i < e.results.length; i++) {
            const text = e.results[i][0].transcript.trim()
            if (!text) continue
            if (e.results[i].isFinal) audio.send('text', { text })
            else caption(text, 'user')
        }
    }
    rec.onerror = (e) => {
        if (e.error === 'not-allowed') toast('Allow the microphone for this page 🎙️')
        else if (e.error === 'network') toast('Browser speech recognition needs internet (Google Chrome, not Chromium)')
    }
    rec.onend = () => { if (state.live && state.browserMic) { try { rec.start() } catch {} } } // Chrome stops it every so often
    try { rec.start() } catch {}
    $('#hint').textContent = `just talk · let ${state.name} finish`
    toast('Listening with Chrome speech recognition 🎙️', 'info')
    return true
}

function hangUp() {
    state.browserMic = false
    try { rec?.abort() } catch {}
    rec = null
    audio.disconnect()
    state.live = state.speaking = false
    $('#picker').classList.remove('locked')
    $('#face').classList.remove('talking')
    $('#call').classList.remove('live')
    $('#call').classList.add('idle')
    $('#call').innerHTML = icon('mic')
    $('#kbd').disabled = true
    $('#typing').hidden = true
    $('#hint').textContent = 'tap to talk'
    pipe.off('ear', 'brain', 'steer', 'voice')
    orb.mode = 'idle'
}

audio.on('close', (reason) => { if (state.live) { hangUp(); if (reason) toast(reason) } })

$('#kbd').onclick = () => {
    $('#typing').hidden = !$('#typing').hidden
    $('#kbd').classList.toggle('on', !$('#typing').hidden)
    if (!$('#typing').hidden) $('#typed').focus()
}
$('#typing').onsubmit = (e) => {
    e.preventDefault()
    const text = $('#typed').value.trim()
    if (text) audio.send('text', { text })
    $('#typed').value = ''
}

// -- what the server tells us ------------------------------------------------------------------------

function caption(text, who) {
    const el = $('#caption')
    el.textContent = text
    el.className = `caption ${who}`
}

const HANDLERS = {
    ready({ steering, llm, barge_in, agents: [agent] }) {
        history.replaceState(null, '', `?p=${picked()}`) // forget only once
        state.name = agent.name
        state.bargeIn = !!barge_in
        if (state.live && !state.typing) $('#hint').textContent = talkHint()
        showStatus({ steering, llm })
        $('#typed').placeholder = `Type to ${agent.name}…`
        pipe.label('brain', llm)
        if (!steering) pipe.label('steer', 'Flux TTS')
        ribbon ||= new Ribbon($('#ribbon'), [{ name: agent.name, color: 'var(--accent)' }])
        dialChips($('#base'), agent.base)
    },

    // you
    user_start() {
        pipe.on('ear', USER_COLOR)
        orb.mode = 'listening'
        caption('…', 'user')
    },
    user_partial({ text }) { caption(text, 'user') },
    user_end({ text }) {
        caption(text, 'user')
        pipe.off('ear')
        pipe.pulse('brain', USER_COLOR)
        state.heardAt = performance.now()
        state.waitingFirstWord = true
    },
    interrupted() {
        if ('speechSynthesis' in window) speechSynthesis.cancel() // a browser-voiced line stops too
        $('#face').classList.remove('talking')
        ribbon?.cut()
        state.speaking = false
        pipe.off('brain', 'steer', 'voice')
    },

    // the agent
    thinking() {
        pipe.on('brain')
        orb.mode = 'thinking'
    },
    llm_first({ ms }) { pipe.stat('brain', `${ms} ms`) },
    llm_done() { pipe.off('brain') },
    sentence({ dials }) {
        const m = mood(dials)
        pipe.pulse('steer', m.color)
        pipe.badge('steer', m.emoji, m.color)
    },
    tts() { pipe.on('steer') },
    tts_audio({ ms }) {
        pipe.off('steer')
        pipe.pulse('voice')
        pipe.stat('steer', `${ms} ms`)
    },
    speak({ text, dials }) {
        const m = mood(dials)
        state.speaking = true
        $('#face').classList.add('talking')
        orb.mode = 'speaking'
        orb.color = m.color
        document.documentElement.style.setProperty('--mood', m.color)
        moodChip($('#mood'), m)
        caption(text, 'agent')
        ribbon.add(state.name, dials, text)
        pipe.on('voice', m.color)
        if (state.waitingFirstWord) {
            state.waitingFirstWord = false
            pipe.stat('voice', `⚡ ${((performance.now() - state.heardAt) / 1000).toFixed(2)} s`)
        }
    },
    turn_done() {
        $('#face').classList.remove('talking')
        state.speaking = false
        state.quietUntil = performance.now() + 700 // her echo dies down before we listen again
        pipe.off('voice')
        orb.mode = 'listening'
        $('#caption').classList.add('faded')
    },

    girl_mood({ value, label, why, delta }) {
        $('#girl-mood').hidden = false
        $('#gm-label').textContent = `${state.name}: ${label} · ${value}`
        $('#gm-fill').style.width = `${value}%`
        $('#meter').innerHTML = Array.from({ length: 5 }, (_, i) =>
            `<span class="${i < Math.round(value / 20) ? 'on' : ''}">${girl() === 'kind' ? '♥' : '💚'}</span>`).join('')
        $('#meter').animate([{ transform: 'scale(1.15)' }, { transform: 'scale(1)' }], 300)
        setFace(value)
        if (delta > 0) burst(girl() === 'kind' ? ['💖', '✨', '🌸'] : ['💚', '😈', '✨'])
        if (delta < 0) {
            burst(girl() === 'kind' ? ['💧', '🥺'] : ['💢', '💨', '🙄'])
            $('#face').classList.add('shake'); setTimeout(() => $('#face').classList.remove('shake'), 400)
        }
        $('#gm-why').textContent = why ? `“${why}”` : ''
        const d = $('#gm-delta')
        d.textContent = delta ? (delta > 0 ? `+${delta}` : `${delta}`) : ''
        d.className = delta > 0 ? 'up' : delta < 0 ? 'down' : ''
    },

    tts_failed({ text, dials }) {
        // Steering hiccuped even after retries: the browser says the line so the demo never goes silent.
        if (!('speechSynthesis' in window)) return
        const u = new SpeechSynthesisUtterance(text)
        const voices = speechSynthesis.getVoices().filter((v) => v.lang.startsWith('en'))
        u.voice = voices.find((v) => /female|samantha|zira|aria|jenny|google us english/i.test(v.name)) || voices[0] || null
        u.pitch = girl() === 'toxic' ? 1.15 : 1.35
        u.rate = dials?.sarcastic || dials?.angry ? 1.05 : 1.0
        caption(text, 'agent')
        speechSynthesis.speak(u)
    },
    stt_backup() {
        toast('Deepgram STT is down, listening with backup recognition 🎙️', 'info')
    },
    stt_off() {
        // Deepgram STT is unavailable: listen with Chrome's built-in recognition instead.
        if (state.typing || state.browserMic) return
        if (!browserMic()) {
            state.typing = true
            if ($('#typing').hidden) $('#kbd').click()
            $('#hint').textContent = 'mic is off · type below · press enter'
            toast('Mic recognition is off, so type to her 💬', 'info')
        }
    },
    unlock() {
        burst(['💖', '💘', '✨', '🥰'])
        if (window.confetti) confetti({ particleCount: 160, spread: 100, colors: ['#FF8FAB', '#FFB38A', '#C59BFF', '#B6FF5C', '#fff'] })
    },
    hangup({ name }) {
        if (!state.live) return
        const el = document.createElement('div')
        el.className = 'hangup'
        el.innerHTML = `<div>📵<br>${name} hung up on you<br><small>tap to try again</small></div>`
        el.onclick = () => el.remove()
        document.body.append(el)
        state.live = false // a late close event doesn't toast
        setTimeout(hangUp, 400) // the last ~0.1 s of her "Bye" is still playing here: don't cut it off
    },

    error({ message }) { toast(message) },
}

audio.on('event', (event) => HANDLERS[event.type]?.(event))
