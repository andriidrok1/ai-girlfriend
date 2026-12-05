"""What she remembers between calls: a small JSON per girl in memory/ (git-ignored).

    mem = memory.load("toxic")          # {} on the first call
    mem = await memory.update(client, model, "toxic", mem, history, mood)
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "memory"
_locks: dict[str, asyncio.Lock] = {}  # one save per girl at a time, each on top of the last
_epochs: dict[str, int] = {}  # bumps on forget(): a call that started before it doesn't write back


def _path(key: str) -> Path:
    return ROOT / f"{key}.json"


def load(key: str) -> dict:
    try:
        return json.loads(_path(key).read_text())
    except Exception:
        return {}


def forget(key: str) -> None:
    _epochs[key] = _epochs.get(key, 0) + 1
    _path(key).unlink(missing_ok=True)


def epoch(key: str) -> int:
    return _epochs.get(key, 0)


def describe(mem: dict) -> str:
    """The memory as a few lines for her system prompt ('' when there's nothing)."""
    parts = []
    for label, field in (("Things you know about him", "facts"), ("Still hurts", "grudges"), ("Plans you made", "plans")):
        if mem.get(field):
            parts.append(f"{label}: " + "; ".join(mem[field]))
    if "last_mood" in mem:
        parts.append(f"How the last call ended: your mood was {mem['last_mood']}/100 ({mem.get('last_note', '')})")
    return "\n".join(parts)


async def update(client, model: str, key: str, mem: dict, history: list[dict], mood: int,
                 since: int | None = None) -> dict:
    """Merge this call into the memory with one small LLM call, and save it. `since`: the epoch() the call
    started at; if she was told to forget after that, nothing is saved."""
    async with _locks.setdefault(key, asyncio.Lock()):
        if since is not None and since != epoch(key):
            return mem
        mem = load(key) or mem  # another call (an old tab still closing) may have saved since we loaded
        new = await _merge(client, model, mem, history, mood)
        if since is not None and since != epoch(key):  # forgotten while the LLM was merging
            return mem
        ROOT.mkdir(exist_ok=True)
        _path(key).write_text(json.dumps(new, indent=1))
        return new


async def _merge(client, model: str, mem: dict, history: list[dict], mood: int) -> dict:
    call = "\n".join(f"{m['role']}: {m['content']}" for m in history if m["role"] in ("user", "assistant"))[-4000:]
    prompt = ("You keep a girlfriend's memory of her phone calls with her boyfriend. Old memory (JSON):\n"
              f"{json.dumps(mem)}\n\nThe call that just happened:\n{call}\n\n"
              "Return the UPDATED memory as JSON with keys: facts (things about HIM and his life only, max 8, short; "
              "never her own life: her cat, her friend Chloe, her job and her habits are not facts about him), "
              "grudges (things he did that still hurt her, max 3, short, with names), plans (things you two "
              "planned, max 3), last_note (how this call ended, max 10 words). Keep old items that still "
              "matter, drop trivial ones. JSON only.")
    from .llm import extra
    r = await client.chat.completions.create(model=model, temperature=0.2, response_format={"type": "json_object"},
                                             **extra(model),
                                             messages=[{"role": "user", "content": prompt}])
    out = json.loads(r.choices[0].message.content)
    lists = {k: out.get(k) or [] for k in ("facts", "grudges", "plans")}  # null or one string instead of a list
    new = {k: [str(x)[:120] for x in ([v] if isinstance(v, str) else v)][:n]
           for (k, v), n in zip(lists.items(), (8, 3, 3))}
    new.update(last_mood=int(mood), last_note=str(out.get("last_note", ""))[:80], updated=int(time.time()))
    return new
