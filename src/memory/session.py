import re
from threading import Lock
from time import monotonic

from src.llm.schemas import Preferences


def update(previous, changes, instruction):
    fields = previous.model_dump()
    fields.update(changes.model_dump(exclude_unset=True))
    text = (instruction or "").lower()
    if re.search(r"\b(more peaceful|more calm)\b", text):
        fields["atmosphere"] = "peaceful"
    if "reduce" in text and "intensity" in text:
        fields["energy"] = max(
            0, (fields["energy"] if fields["energy"] is not None else 0.5) - 0.2
        )
    return Preferences(**fields)


class Sessions:
    def __init__(self):
        self.entries = {}
        self.lock = Lock()

    def read(self, key):
        with self.lock:
            self.entries = {k: v for k, v in self.entries.items() if v[0] > monotonic()}
            return self.entries.get(key, (0, Preferences(), []))[1:]

    def save(self, key, prefs, history, ttl):
        with self.lock:
            if len(self.entries) >= 512 and key not in self.entries:
                self.entries.pop(min(self.entries, key=lambda k: self.entries[k][0]))
            self.entries[key] = (monotonic() + ttl, prefs, history[-4:])

    def clear(self, key):
        with self.lock:
            self.entries.pop(key, None)
