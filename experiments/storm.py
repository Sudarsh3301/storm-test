"""Storm Test on one real matter: what do the exhibits say about the brief's own pillars that the brief does not say?
usage (WSL, GPU): ~/afm/.venv/bin/python storm.py BRIEF.txt OUT.json EXHIBIT.txt [EXHIBIT.txt ...]
1 pillars = the headings under the ARGUMENT part of the brief's table of contents
2 a passage of an exhibit is relevant if the model gives it 0.5 or more for a pillar
3 the passage is a gap if the brief's best passage for it gets less than 0.5; rank = relevance to the pillar minus coverage in the brief"""
import collections, json, pathlib, re, sys
from delete_test import sentences

POOL, K = 30, 8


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


def pillars(path):
    T = "\n".join(t for _, t in read(path)); a = re.search(r"TABLE OF CONTENTS", T); b = re.search(r"TABLE OF AUTHORITIES", T[a.end():]); toc = T[a.end():a.end() + b.start()]
    toc = " ".join(toc.split("\n")); arg = re.search(r"\b(?:LEGAL\s+)?ARGUMENTS?\b\s*\.{3,}\s*\d+", toc, re.I); toc = toc[arg.end():]
    H = [re.sub(r"^\s*(?:\(?[a-z0-9IVX]{1,4}[.)]\s+)+", "", re.sub(r"\s+", " ", h), flags=re.I).strip() for h in re.split(r"\s*\.{3,}\s*\d*", toc)]
    return [h for h in H if len(h.split()) >= 3 and not re.match(r"(?:CONCLUSION|CERTIFICATE)", h, re.I)]


def top(vec, X, q, k):
    s = (X @ vec.transform([q]).T).toarray().ravel(); return [int(i) for i in s.argsort()[::-1][:k]]


def run(brief, exhibits, model):
    from sklearn.feature_extraction.text import TfidfVectorizer
    P = pillars(brief); B = passages(brief); M = [p for e in exhibits for p in passages(e)]
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit([p["text"] for p in B + M]); BX, MX = v.transform([p["text"] for p in B]), v.transform([p["text"] for p in M])
    ask = [(i, j) for i, h in enumerate(P) for j in top(v, MX, h, POOL)]
    rel = dict(zip(ask, model([{"need": P[i], "text": M[j]["text"]} for i, j in ask])))
    best = {}
    for (i, j), s in rel.items():
        if s >= 0 and s > best.get(j, (None, -1))[1]: best[j] = (i, s)
    look = [(j, k) for j in best for k in top(v, BX, M[j]["text"], K)]
    cov = dict(zip(look, model([{"need": M[j]["text"], "text": B[k]["text"]} for j, k in look]))) if look else {}
    G = []
    for j, (i, s) in best.items():
        k, c = max(((k, cov[j, k]) for jj, k in look if jj == j), key=lambda x: x[1])
        G.append({**M[j], "pillar": P[i], "relevance": round(s, 2), "covered": round(c, 2), "gap": c < 0, "rank_score": round(s - c, 2), "closest_in_brief": B[k]["text"], "brief_line": B[k]["line"]})
    G.sort(key=lambda g: (-g["gap"], -g["rank_score"]))
    return {"pillars": P, "brief_passages": len(B), "matter_passages": len(M), "asked": len(ask), "relevant": len(best), "checked": len(look), "gaps": G}


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        p = pillars(sys.argv[2]); print(len(p)); [print(" -", h) for h in p]; print([len(passages(f)) for f in sys.argv[2:]])
    else:
        from matter_test import instinct
        r = run(sys.argv[1], sys.argv[3:], instinct); json.dump(r, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print({k: v for k, v in r.items() if k not in ("gaps", "pillars")}, "| gaps", sum(g["gap"] for g in r["gaps"]))
