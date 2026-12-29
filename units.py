"""Scan with whole question + answer units, and 3 small questions to Jev in place of 1.
usage: python units.py OUT.json ENV_FILE BRIEF.txt+MORE.txt RECORD.txt ...     ENV_FILE = --cost counts only"""
import json, os, pathlib, re, sys
import graph, jev_scan, storm

ASKS = {
    "danger": ("How does the brief treat this exhibit text?", jev_scan.DANGER),
    "helps": ("Which side does this exhibit text help?", {"brief": "The side that wrote the brief", "other": "The other side", "none": "Neither side, or it is not about the dispute"}),
    "brief": ("Compare this exhibit text with the brief.", {"same": "The brief already says this", "against": "It goes against something that the brief says", "new": "The brief says nothing about this fact"}),
}
FURN = re.compile(r"Page \d+\s*of|Preserving The Record|Court Reporting|Direct by|Cross by")


def units(path, low=25, high=110):
    """A testimony unit starts at a question and holds its answer. Other documents: sentences joined to 25 words or more."""
    L = [(n, re.sub(r"^\d{1,2}\s+(?=\S)", "", " ".join(l.split()))) for n, l in enumerate(open(path, encoding="utf-8", errors="replace").read().split("\n"), 1)]
    L = [(n, t) for n, t in L if t and not FURN.search(t) and not re.fullmatch(r"\W*(?:\w?\d\w{0,2}|\w{1,2})\W*", t) or re.fullmatch(r"[A0-9]?\s*(?:No|Yes|Okay|Right)\W*", t)]
    qa = sum(bool(re.match(r"[Q0]o?\s+[A-Z]", t)) for _, t in L) > 40; out, cur = [], []
    if not qa: return [{"file": pathlib.Path(path).name, "line": p["line"], "text": s} for p in storm.passages(path) for s in jev_scan.sentences(p["text"]) if len(s.split()) >= 8]
    size = lambda c: sum(len(t.split()) for _, t in c)
    for n, t in L:
        if cur and (re.match(r"[Q0]o?\s+[A-Z(]", t) and size(cur) >= low or size(cur) >= high): out.append(cur); cur = []
        cur.append((n, t))
    return [{"file": pathlib.Path(path).name, "line": c[0][0], "text": " ".join(t for _, t in c)} for c in out + [cur] if size(c) >= 8]


def grams(t): w = re.findall(r"[a-z]{2,}", t.lower()); return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def unique(U):
    """The same deposition is often filed twice, with different scan errors. Keep 1 copy."""
    keep, at = [], {}
    for u in U:
        g = grams(u["text"]); C = {}
        for x in g:
            for i in at.get(x, ()): C[i] = C.get(i, 0) + 1
        if g and C and max(C.values()) >= .7 * len(g): continue
        for x in g: at.setdefault(x, []).append(len(keep))
        keep.append(u)
    return keep


if __name__ == "__main__":
    out, env, briefs, files = sys.argv[1], sys.argv[2], sys.argv[3].split("+"), sys.argv[4:]
    files.sort(key=lambda f: "deposition" not in f)   # the full transcript is kept, not the excerpt
    U = unique([u for f in files for u in units(f)]); B = "\n".join(p["text"] for b in briefs for p in storm.passages(b)); w = sum(len(u["text"].split()) for u in U)
    n = -(-len(U) // jev_scan.SIZE); print(len(U), "units |", w, "words | about $", round(3 * (n * len(B.split()) * 1.5 + w * 1.45 + len(U) * 90) * jev_scan.PRICE, 3), flush=True)
    if env != "--cost":
        jev_scan.STOP = float(os.environ.get("STOP", .1)); key, spent = graph.load_key(env), [0, None]
        for k, q in ASKS.items():
            jev_scan.ASK[k] = q
            for u, p in zip(U, jev_scan.ask(key, B, U, k, spent)): u[k] = p
        print(f"${spent[0] * jev_scan.PRICE:.4f}", spent[1])
    json.dump(U, open(out, "w", encoding="utf-8"), ensure_ascii=False)
