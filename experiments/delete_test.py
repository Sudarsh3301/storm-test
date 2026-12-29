"""Deletion Test: delete the text of one supporting section from a real brief. Which point lost its support?
The model sees each point (the lawyer's own heading) and the 5 closest sentences left in the brief. Headings are never part of the searched text.
Every point that was not deleted is the harmless control.
usage: python delete_test.py inputs                              (CPU) writes data/del_inputs.jsonl and data/del_trials.jsonl
       ~/afm/.venv/bin/python delete_test.py finecat|deberta|kev [N]  (WSL, GPU)
       python delete_test.py score"""
import collections, json, pathlib, random, re, sys, time

D = pathlib.Path(__file__).parent.parent / "data"
load = lambda n: [json.loads(l) for l in open(D / f"{n}.jsonl", encoding="utf-8")]
def save(n, R):
    with open(D / f"{n}.jsonl", "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in R)
def sentences(t):   # ponytail: regex splitter, legal abbreviations cause some extra splits; use a legal splitter if it matters
    S = re.split(r"(?<=[a-z0-9)\"”][.?!])[\"”]?\s+(?=[A-Z\"“])", t)
    return [" ".join(s.split()[:70]) for s in S if len(s.split()) >= 6]


def inputs(per_brief=3, k=5):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    rng = random.Random(0); by = collections.defaultdict(list)
    for b in load("briefs_dev"): by[b["case"]].append(b)
    X, trials = {}, []
    for case in sorted(by):
        b = rng.choice(by[case]); P = b["parts"]
        S = [(i, s) for i, p in enumerate(P) for s in sentences(p["text"])]; own = collections.Counter(i for i, _ in S)
        pts = [i for i, p in enumerate(P) if not p["children"] and len(p["text"].split()) >= 100 and own[i] >= 3]
        if len(pts) < 4: continue
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english"); M = v.fit_transform([s for _, s in S]); C = (M @ v.transform([P[i]["point"] for i in pts]).T).toarray()
        for gone in [None] + rng.sample(pts, min(per_brief, len(pts))):
            keep = [j for j, (i, _) in enumerate(S) if i != gone]; row = {}
            for c, i in enumerate(pts):
                order = sorted(keep, key=lambda j: -C[j, c])[:k]; text = "\n".join(S[j][1] for j in sorted(order))
                key = f"{b['file']}|{i}|{hash_(text)}"; X[key] = {"key": key, "need": P[i]["point"], "text": text}
                row[str(i)] = [key, float(C[order[0], c]), float(C[order, c].mean())]
            trials.append({"file": b["file"], "gone": gone, "points": row})
    save("del_inputs", list(X.values())); save("del_trials", trials)
    n = [len(t["points"]) for t in trials if t["gone"] is not None]
    print("briefs", len({t["file"] for t in trials}), "| deletions", len(n), "| points per brief, median", sorted(n)[len(n) // 2], "| different model inputs", len(X))


def hash_(t):
    import hashlib
    return hashlib.md5(t.encode()).hexdigest()[:12]


def score():
    T = load("del_trials"); I = load("del_inputs"); S = {"TF-IDF, closest sentence": None, "TF-IDF, mean of 5": None}
    for m in ("deberta", "kev", "finecat"):
        if (D / f"del_{m}.jsonl").exists(): S[m] = {i["key"]: p for i, p in zip(I, load(f"del_{m}"))}
    full = {t["file"]: t for t in T if t["gone"] is None}; cut = [t for t in T if t["gone"] is not None]
    print(f"{len(cut)} deletions in {len(full)} briefs. Guess: first {sum(1 / len(t['points']) for t in cut) / len(cut):.3f}")
    for name, P in S.items():
        col = 1 if "closest" in name else 2; val = lambda x: x[col] if P is None else P[x[0]]["present"]
        first = top3 = drop = pair = pairs = 0
        for t in cut:
            v = {i: val(x) for i, x in t["points"].items()}; g = str(t["gone"]); F = full[t["file"]]["points"]
            others = [x for i, x in v.items() if i != g]; lower = sum(x < v[g] for x in others) + 0.5 * sum(x == v[g] for x in others)
            first += lower < 0.5; top3 += lower < 3; pair += len(others) - lower; pairs += len(others)
            d = {i: val(F[i]) - v[i] for i in v}; drop += all(d[g] > d[i] for i in d if i != g)
        line = f"{name:26s} only the shortened brief: right point first {first / len(cut):.3f}, in lowest 3 {top3 / len(cut):.3f}, beats a kept point {pair / pairs:.3f} | before vs after: right point falls most {drop / len(cut):.3f}"
        if P is not None:
            a = lambda x: max(P[x[0]], key=P[x[0]].get); whole = [a(x) for t in full.values() for x in t["points"].values()]
            both = [t for t in cut if a(full[t["file"]]["points"][str(t["gone"])]) == "present"]
            kept = [(a(full[t["file"]]["points"][i]), a(x)) for t in cut for i, x in t["points"].items() if i != str(t["gone"])]
            line += f"\n{'':26s} whole brief: says present {whole.count('present') / len(whole):.3f} {dict(collections.Counter(whole))} | present before, not after: deleted {sum(a(t['points'][str(t['gone'])]) != 'present' for t in both) / max(1, len(both)):.3f} of {len(both)}, kept {sum(y != 'present' for x, y in kept if x == 'present') / max(1, sum(x == 'present' for x, _ in kept)):.3f}"
        print(line)


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("inputs", "score"): globals()[what]()
    else:
        import first_check
        R = load("del_inputs"); n = int(sys.argv[2]) if len(sys.argv) > 2 else None; R = R[:n]; t = time.time(); P = first_check.kev(R, "brief") if what == "kev" else getattr(first_check, what)(R)
        print(f"{what}: {len(R)} rows in {time.time() - t:.0f}s")
        if n: print([max(p, key=p.get) for p in P])
        else: save(f"del_{what}", P)
