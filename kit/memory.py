"""What she remembers between calls: a small JSON per girl in memory/ (git-ignored).

    mem = memory.load("toxic")          # {} on the first call
    mem = await memory.update(client, model, "toxic", mem, history, mood)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "memory"


def _path(key: str) -> Path:
    return ROOT / f"{key}.json"


def load(key: str) -> dict:
    try:
        return json.loads(_path(key).read_text())
    except Exception:
        return {}


def forget(key: str) -> None:
    _path(key).unlink(missing_ok=True)


def describe(mem: dict) -> str:
    """The memory as a few lines for her system prompt ('' when there's nothing)."""
    parts = []
    for label, field in (("Things you know about him", "facts"), ("Still hurts", "grudges"), ("Plans you made", "plans")):
        if mem.get(field):
            parts.append(f"{label}: " + "; ".join(mem[field]))
    if "last_mood" in mem:
        parts.append(f"How the last call ended: your mood was {mem['last_mood']}/100 ({mem.get('last_note', '')})")
    return "\n".join(parts)


async def update(client, model: str, key: str, mem: dict, history: list[dict], mood: int) -> dict:
    """Merge this call into the memory with one small LLM call, and save it."""
    call = "\n".join(f"{m['role']}: {m['content']}" for m in history if m["role"] in ("user", "assistant"))[-4000:]
    prompt = ("You keep a girlfriend's memory of her phone calls with her boyfriend. Old memory (JSON):\n"
              f"{json.dumps(mem)}\n\nThe call that just happened:\n{call}\n\n"
              "Return the UPDATED memory as JSON with keys: facts (things about him and his life, max 8, short), "
              "grudges (things he did that still hurt her, max 3, short, with names), plans (things you two "
              "planned, max 3), last_note (how this call ended, max 10 words). Keep old items that still "
              "matter, drop trivial ones. JSON only.")
    from .llm import extra
    r = await client.chat.completions.create(model=model, temperature=0.2, response_format={"type": "json_object"},
                                             **extra(model),
                                             messages=[{"role": "user", "content": prompt}])
    out = json.loads(r.choices[0].message.content)
    new = {k: [str(x)[:120] for x in out.get(k, [])][:n] for k, n in (("facts", 8), ("grudges", 3), ("plans", 3))}
    new.update(last_mood=int(mood), last_note=str(out.get("last_note", ""))[:80], updated=int(time.time()))
    ROOT.mkdir(exist_ok=True)
    _path(key).write_text(json.dumps(new, indent=1))
    return new
