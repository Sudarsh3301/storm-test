"""Reads a filed document: lines without page furniture, joined into passages."""
import collections, pathlib, re


def read(path):
    """-> [(line number, text)] without page furniture: line numbers, and any line that appears 5 times or more."""
    L = [(n, " ".join(l.split())) for n, l in enumerate(open(path, encoding="utf-8", errors="replace").read().split("\n"), 1)]
    key = lambda t: re.sub(r"\d+", "#", t); C = collections.Counter(key(t) for _, t in L)
    return [(n, t) for n, t in L if t and not re.fullmatch(r"[\d.\s]+", t) and C[key(t)] < 5]


def passages(path, size=90):
    out, cur, start = [], [], None
    for n, t in read(path):
        if start is None: start = n
        cur.append(t)
        if sum(len(x.split()) for x in cur) >= size and re.search(r"[.;:?!][\"”)]?$", t) or sum(len(x.split()) for x in cur) >= size * 2:
            out.append({"file": pathlib.Path(path).name, "line": start, "end": n, "text": " ".join(cur)}); cur, start = [], None
    if cur: out.append({"file": pathlib.Path(path).name, "line": start, "end": n, "text": " ".join(cur)})
    return out
