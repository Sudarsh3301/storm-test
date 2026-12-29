"""Three-state test on real cases, no created labels. Each point of a brief gets 1 of 3 answers:
in brief     = the point's section is still in the brief
matter only  = code moved the section out of the brief and into the matter (the other briefs of the same case)
nowhere      = the point comes from a different case
usage: python matter_test.py inputs PATH/preprocessed.jsonl       (CPU) writes data/mat_q.jsonl and data/mat_pairs.jsonl
       ~/afm/.venv/bin/python matter_test.py instinct|finecat [N]  (WSL, GPU)
       python matter_test.py score"""
import collections, hashlib, itertools, json, pathlib, random, re, sys, time
import numpy as np

D = pathlib.Path(__file__).parent.parent / "data"
load = lambda n: [json.loads(l) for l in open(D / f"{n}.jsonl", encoding="utf-8")]
def save(n, R):
    with open(D / f"{n}.jsonl", "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in R)
LABELS, K = ["in brief", "matter only", "nowhere"], 8


def passages(text, size=90):
    """Whole sentences joined to about 90 words."""
    from delete_test import sentences
    out, cur = [], []
    for s in sentences(text):
        cur.append(s)
        if sum(len(x.split()) for x in cur) >= size: out.append(" ".join(cur)); cur = []
    return out + ([" ".join(cur)] if cur else [])


def inputs(raw):
    import ast
    from sklearn.feature_extraction.text import TfidfVectorizer
    from prepare_briefs import clean
    rng = random.Random(0); B = collections.defaultdict(list)
    for b in load("briefs_dev"): B[b["case"]].append(b)
    files = collections.defaultdict(list)
    for l in open(raw, encoding="utf-8", errors="replace"):
        r = json.loads(l); c = str(r.get("docket_num", r.get("d")))
        if c not in B: continue
        s = r.get("sec") or r.get("sections_final"); s = ast.literal_eval(s) if isinstance(s, str) else s
        files[c].append((r.get("filename", r.get("f")), [clean(x["original_text"]) for x in s or []]))
    Q, pairs, seen, cases = [], [], {}, sorted(B)
    leaf = lambda b: [i for i, p in enumerate(b["parts"]) if not p["children"] and len(p["text"].split()) >= 100]
    for c in cases:
        b = rng.choice(B[c]); P = b["parts"]; pts = leaf(b); fb = rng.choice(B[rng.choice([x for x in cases if x != c])])
        M = [p for f, S in files[c] if f != b["file"] for t in S for p in passages(t)]
        if len(M) < 50: continue
        O = [(i, x) for i, p in enumerate(P) for x in passages(p["text"])]
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit([x for _, x in O] + M); OM, MM = v.transform([x for _, x in O]), v.transform(M)
        idf = dict(zip(v.get_feature_names_out(), v.idf_)); tok = lambda t: [w for w in re.findall(r"\b\w\w+\b", t.lower()) if w in idf]
        def side(X, T, q, need):
            s = (X @ q.T).toarray().ravel(); top = s.argsort()[::-1][:K]; W = tok(need)
            windows = [W[i:i + 3] for i in range(max(1, len(W) - 2))]; sets = [set(tok(T[j])) for j in top]
            # part check: every 3-word piece of the point needs 1 passage that covers it (rare words count more)
            part = [max((sum(idf[w] for w in g if w in z) / sum(idf[w] for w in g) for z in sets), default=0) if g else 0 for g in windows]
            ids = []
            for j in top:
                k = (need, T[j])
                if k not in seen: seen[k] = len(pairs); pairs.append({"need": need, "text": T[j]})
                ids.append(seen[k])
            return {"words": float(np.sort(s)[::-1][:5].mean()), "parts": float(np.mean(part)), "pairs": ids}
        for g in rng.sample(pts, 2):
            keep = np.array([i != g for i, _ in O]); own = [x for _, x in O]
            for lab, need in (("matter only", P[g]["point"]), ("in brief", P[rng.choice([i for i in pts if i != g])]["point"]), ("nowhere", fb["parts"][rng.choice(leaf(fb))]["point"])):
                q = v.transform([need]); from scipy.sparse import vstack
                br = side(OM[keep], [x for x, k in zip(own, keep) if k], q, need); ma = side(vstack([MM, OM[~keep]]), M + [x for x, k in zip(own, keep) if not k], q, need)
                Q.append({"case": c, "label": lab, "need": need, "brief": br, "matter": ma})
    save("mat_q", Q); save("mat_pairs", pairs); print("cases", len({q["case"] for q in Q}), "| questions", len(Q), "| model pairs", len(pairs))


def instinct(R, instruction="Given a point from a legal brief, judge if the passage argues or supports this same point"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = pathlib.Path.home() / "afm/models/instinct-0.8b"; tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    net = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    system = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    ids = lambda ws: sorted({e[0] for w in ws for s in (w, " " + w) for e in [tok.encode(s, add_special_tokens=False)] if len(e) == 1}); YES, NO = ids(["yes", "Yes"]), ids(["no", "No"])
    text = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": f"<Instruct>: {instruction}\n<Query>: {r['need']}\n<Document>: {r['text']}"}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in R]
    order = sorted(range(len(R)), key=lambda i: len(text[i])); out = [None] * len(R); t = time.time()
    with torch.no_grad():
        for a in range(0, len(R), 16):
            ix = order[a:a + 16]; e = tok([text[i] for i in ix], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            z = torch.log_softmax(net(**e, logits_to_keep=1).logits[:, -1].float(), -1)
            for i, s in zip(ix, (z[:, YES].logsumexp(-1) - z[:, NO].logsumexp(-1)).tolist()): out[i] = s
            if a % 1600 == 0: print(a, f"{time.time() - t:.0f}s", flush=True)
    print("peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 2)); return out


def finecat(R):   # not part of the engine: only used to find moved points that the brief still repeats elsewhere
    import first_check
    return [p["present"] for p in first_check.finecat(R)]


def score():
    Q = load("mat_q"); have = {m: load(f"mat_{m}") for m in ("instinct", "finecat") if (D / f"mat_{m}.jsonl").exists()}
    F = {}
    for m in ("words", "parts"): F[m] = np.array([[q[s][m] for s in ("brief", "matter")] for q in Q])
    if "instinct" in have: F["instinct"] = np.array([[max(have["instinct"][i] for i in q[s]["pairs"]) for s in ("brief", "matter")] for q in Q])
    y = np.array([LABELS.index(q["label"]) for q in Q]); fold = np.array([int(hashlib.md5(q["case"].encode()).hexdigest(), 16) // 10 % 2 for q in Q])
    subsets = {"all questions": np.ones(len(Q), bool)}
    if "finecat" in have: subsets["without points that the brief repeats elsewhere"] = np.array([not (q["label"] == "matter only" and max(have["finecat"][i] for i in q["brief"]["pairs"]) > 0.8) for q in Q])
    def say(X, tb, tm, d): return np.where((X[:, 0] >= tb) & (X[:, 0] >= X[:, 1] - d), 0, np.where(X.max(1) >= tm, 1, 2))   # brief first, then matter, else nowhere
    def balanced(p, t): return np.mean([np.mean(p[t == c] == c) for c in range(3)])
    for name, use in subsets.items():
        print(f"\n{name}: {use.sum()} questions, {dict(collections.Counter(LABELS[i] for i in y[use]))}. Guess: 0.333")
        names = [c for n in range(1, len(F) + 1) for c in itertools.combinations(F, n)]
        for c in names:
            pred = np.zeros(len(Q), int)
            for f in (0, 1):   # limits are set on one half of the cases and scored on the other half
                tr, te = use & (fold != f), use & (fold == f); X = sum((F[m] - F[m][tr].mean()) / F[m][tr].std() for m in c); g = np.quantile(X[tr], np.linspace(.05, .95, 19)); sd = X[tr].std()
                best = max(itertools.product(g, g, sd * np.array([0, .1, .2, .3, .5, .8, 9])), key=lambda a: balanced(say(X[tr], *a), y[tr])); pred[te] = say(X[te], *best)
            rec = [np.mean(pred[use & (y == k)] == k) for k in range(3)]; cs = np.array([q["case"] for q in Q])[use]; ok = (pred == y)[use]; u = sorted(set(cs)); r = np.random.default_rng(0); by = {k: ok[cs == k] for k in u}
            bs = [np.concatenate([by[k] for k in r.choice(u, len(u))]).mean() for _ in range(500)]
            print(f"  {'+'.join(c):24s} mean of the 3 groups {np.mean(rec):.3f} | " + " ".join(f"{l} {x:.2f}" for l, x in zip(LABELS, rec)) + f" | correct {ok.mean():.3f} [{np.quantile(bs, .025):.3f}, {np.quantile(bs, .975):.3f}]")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "inputs": inputs(sys.argv[2])
    elif w == "score": score()
    else:
        R = load("mat_pairs"); n = int(sys.argv[2]) if len(sys.argv) > 2 else None; t = time.time(); P = globals()[w](R[:n]); print(w, len(P), "pairs in", round(time.time() - t), "s")
        print(P[:8]) if n else save(f"mat_{w}", P)
