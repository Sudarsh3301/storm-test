"""Compare the brief's own quotes with the originals. No model.  usage: python quotes.py BRIEF.txt RECORD.txt [RECORD.txt ...]
Reports: CUT (what "..." or "***" removed), CHANGED ([word] in place of the original words)."""
import difflib, pathlib, re, sys
import storm

W = lambda t: re.findall(r"[a-z0-9]+", t.lower())


def spans(path):
    """Quoted text of 6+ words, and block quotes around ***."""
    L = storm.read(path); T, pos = "", []
    for n, t in L: pos.append((len(T), n)); T += t + " "
    line = lambda c: max(n for a, n in pos if a <= c); out = []
    for m in re.finditer(r"[\"\u201c]([^\"\u201c\u201d]{30,900})[\"\u201d]", T): out.append((line(m.start()), m.group(1)))
    for m in re.finditer(r"\*\s?\*\s?\*", T): out.append((line(m.start()), " ".join(T[:m.start()].split()[-14:]) + " *** " + " ".join(T[m.end():].split()[:14])))
    return out


def locate(words, R, near=None, tail=False):
    """Position of a run of words in the record; the last (or first) 5 words must match exactly."""
    k = words[-5:] if tail else words[:5]
    if len(k) < 4: return None
    hit = [i for i in R["at"].get(k[0], []) if R["w"][i:i + len(k)] == k]
    hit = [i for i in hit if near is None or 0 <= i - near < 400]
    return (hit[0] + (len(k) if tail else 0)) if hit else None


def load(path):
    w, lines = [], []
    for n, t in storm.read(path):
        for x in W(t): w.append(x); lines.append(n)
    at = {}
    for i, x in enumerate(w): at.setdefault(x, []).append(i)
    return {"file": pathlib.Path(path).name, "w": w, "line": lines, "at": at}


def check(brief, record):
    R = [load(r) for r in record]; out = []
    for n, q in spans(brief):
        for m in re.finditer(r"(\.\s?\.\s?\.|\u2026|\*\s?\*\s?\*)", q):   # something was cut
            a, b = W(re.sub(r"\[[^\]]*\]", " ", q[:m.start()])), W(re.sub(r"\[[^\]]*\]", " ", q[m.end():]))
            for r in R:
                i = locate(a, r, tail=True)
                if i is None: continue
                j = locate(b, r, near=i) if len(b) >= 4 else min(i + 160, len(r["w"]))
                if j is not None and j > i: out.append(("CUT", n, " ".join(q.split())[:160], r["file"], r["line"][i], " ".join(r["w"][i:min(j, i + 160)]))); break
        for m in re.finditer(r"\[([A-Za-z][^\]]{1,60})\]", q):   # a word was replaced
            a, b = W(q[:m.start()]), W(q[m.end():])
            for r in R:
                i = locate(a, r, tail=True)
                if i is None: continue
                j = locate(b, r, near=i) if len(b) >= 4 else i + 3
                if j is not None and 0 <= j - i <= 12 and r["w"][i:j] != W(m.group(1)): out.append(("CHANGED", n, f"[{m.group(1)}] in: " + " ".join(q.split())[:130], r["file"], r["line"][i], " ".join(r["w"][i:j]) or "(added)")); break
    return list(dict.fromkeys(out))


if __name__ == "__main__":
    for kind, n, q, f, l, was in check(sys.argv[1], sys.argv[2:]): print(f"{kind} brief line {n}: {q}\n    original ({f}:{l}): {was}")
