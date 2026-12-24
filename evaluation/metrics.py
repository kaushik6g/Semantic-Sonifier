"""Transparent lexical proxies. No reference label is inferred from a prediction."""

import re
from statistics import mean


def words(text):
    return set(re.findall(r"\w+", text.casefold())) - {
        "a",
        "an",
        "and",
        "is",
        "on",
        "at",
        "of",
        "in",
        "the",
        "with",
        "to",
        "are",
    }


def coverage(source, target):
    terms = words(source)
    return len(terms & words(target)) / max(1, len(terms))


def evaluate(req, scene):
    text = " ".join([scene.scene_summary, scene.environment, *scene.visual_elements])
    mood = max(req.mood_scores, key=req.mood_scores.get)
    signals = {
        "relevance": coverage(req.caption, text),
        "mood_agreement": float(mood.casefold() == scene.primary_emotion.casefold()),
        "consistency": coverage(" ".join(scene.visual_elements), req.caption),
    }
    pairs = [
        ("day", "night"),
        ("indoor", "outdoor"),
        ("sunny", "rainy"),
        ("empty", "crowded"),
    ]
    signals["noncontradiction"] = float(
        not any(
            a in words(req.caption) and b in words(text) and b not in words(req.caption)
            for pair in pairs
            for a, b in (pair, pair[::-1])
        )
    )
    prefs = req.preferences.model_dump(exclude_none=True)
    requested = [
        v
        for k, value in prefs.items()
        if k != "energy"
        for v in (value if isinstance(value, list) else [value])
    ]
    adherence = [
        coverage(
            v,
            " ".join(scene.user_preferences_applied)
            + " "
            + scene.primary_emotion
            + " "
            + text,
        )
        for v in requested
    ]
    if "energy" in prefs:
        adherence.append(1 - abs(prefs["energy"] - scene.energy_level))
    if adherence:
        signals["preference_adherence"] = mean(adherence)
    feedback = [k for k, v in signals.items() if v < 0.8]
    return dict(score=mean(signals.values()), feedback=feedback, **signals)
