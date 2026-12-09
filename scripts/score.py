"""Rule-based scoring of answers against reference answers."""
from __future__ import annotations

import re

_CORP = {"inc", "llc", "ltd", "limited", "co", "corp", "corporation", "company", "gmbh", "ag", "sa", "plc", "lp",
         "l", "p", "s", "a"}
_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
NOT_FOUND = re.compile(r"not found in the provided sources|does not contain|no information", re.I)


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("&", " and ").replace("'s ", " ").replace("'s,", ",")
    toks = re.sub(r"[^a-z0-9]+", " ", s).split()
    return " ".join(toks)


def norm_name(s: str) -> str:
    return " ".join(t for t in norm(s).split() if t not in _CORP)


def mentioned(answer_n: str, aliases: list[str]) -> bool:
    padded = f" {answer_n} "
    return any(a and f" {a} " in padded for a in (norm_name(x) for x in aliases))


SCORER_VERSION = 2
_OPENS_NOT_FOUND = re.compile(r"\s*not found\b", re.I)
_BRACKETED = re.compile(r"\[[^\]]*\]|\u3010[^\u3011]*\u3011")
_TYPOGRAPHIC = str.maketrans({**dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
                              **dict.fromkeys("\u00a0\u202f\u2009\u2007", " ")})


def score(q: dict, answer: str, version: int = SCORER_VERSION) -> dict:
    if version not in (1, 2):
        raise ValueError(f"unknown scorer version {version}")
    kind, gold = q["kind"], q["gold"]
    if version >= 2:
        answer = answer.translate(_TYPOGRAPHIC)
    if NOT_FOUND.search(answer) and len(answer) < 160:
        return {"score": 0.0, "detail": "answered not found"}
    if version >= 2 and _OPENS_NOT_FOUND.match(answer):
        return {"score": 0.0, "detail": "opens with not found"}
    if kind == "list":
        a = norm_name(answer)
        found = [g for g, aliases in gold.items() if mentioned(a, aliases)]
        masked = f" {a} "
        for g in found:
            for alias in sorted((norm_name(x) for x in gold[g]), key=len, reverse=True):
                if alias:
                    masked = masked.replace(f" {alias} ", " | ")
        fps = [u for u, aliases in (q.get("universe") or {}).items() if u not in gold and mentioned(masked, aliases)]
        tp = len(found)
        recall = tp / len(gold)
        precision = tp / (tp + len(fps)) if tp + len(fps) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"score": f1, "recall": recall, "precision": precision, "missed": [g for g in gold if g not in found],
                "false_positives": fps}
    if kind == "count":
        text = _BRACKETED.sub(" ", answer) if version >= 2 else answer
        m = re.search(r"\b(\d+)\b", text)
        val = int(m.group(1)) if m else next((v for w, v in _WORDS.items() if re.search(rf"\b{w}\b", text, re.I)), None)
        return {"score": float(val == gold), "answered": val, "gold": gold}
    if kind == "number":
        hit = [g for g in gold if re.search(r"(?<![\d.])" + re.escape(g) + r"(?![\d])", answer)]
        return {"score": float(bool(hit)), "matched": hit}
    if kind == "regex":
        texts = [answer, re.sub(r"\s*\([^)]*\)", "", answer)] if version >= 2 else [answer]
        return {"score": float(any(re.search(p, t, re.I) for p in gold for t in texts))}
    raise ValueError(kind)
