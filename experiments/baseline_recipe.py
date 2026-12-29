"""TF-IDF + logistic regression given the same recipe as the neural model (full + cut + harmless rows). DEV split, CPU only.
Also: how often the closest 5 sentences hold the evidence when the search uses the need text alone.
usage: python baseline_recipe.py"""
import collections, json, pathlib, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

D = pathlib.Path(__file__).parent.parent / "data"
load = lambda n: [json.loads(l) for l in open(D / f"{n}.jsonl", encoding="utf-8")]
tr, dv = load("rows_train"), load("rows_dev")
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=60000)
vec.fit([s for r in {r["doc"]: r for r in tr}.values() for s in r["spans"]])
need = {r["key"]: r["need"] for r in tr}
Qev = {k: vec.transform([" ".join([need[k]] + [r["spans"][i] for r in tr if r["key"] == k for i in r["evidence"]])]) for k in need}
Qtx = {k: vec.transform([need[k]]) for k in need}
S = {r["doc"]: vec.transform(r["spans"]) for r in tr + dv}
rank = lambda r, Q: [int(i) for i in np.asarray((S[r["doc"]] @ Q[r["key"]].T).todense()).ravel().argsort()[::-1]]
marked = [r for r in dv if r["evidence"]]
for name, Q in (("need text + training evidence", Qev), ("need text alone", Qtx)):
    print("closest 5 hold marked evidence,", name, [f"top {k}: {np.mean([bool(set(rank(r, Q)[:k]) & set(r['evidence'])) for r in marked]):.3f}" for k in (5, 10)])


def versions(r):
    order = rank(r, Qev); ev = set(r["evidence"]); other = [i for i in order[:5] if i not in ev]
    V = {"full": set()}
    if ev: V["cut"] = ev
    if ev & set(order[:5]) and other: V["harmless"] = set(other[:len(ev)])
    return {v: (" ".join(r["spans"][i] for i in sorted([i for i in order if i not in g][:5])), "nowhere" if v == "cut" else r["label"]) for v, g in V.items()}


T = [(r["key"], versions(r)) for r in tr]; E = [(r["key"], versions(r)) for r in dv]
print("dev pairs where the 5 sentences are the same before and after the cut:", sum("cut" in v and v["cut"][0] == v["full"][0] for _, v in E), "of", sum("cut" in v for _, v in E))
for name, use in (("normal training", ["full"]), ("recipe", ["full", "cut", "harmless"])):
    M = {}
    for k in need:
        X = [v[u] for key, v in T if key == k for u in use if u in v]; t = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        M[k] = (t, LogisticRegression(C=10, max_iter=2000, class_weight="balanced").fit(t.fit_transform([x for x, _ in X]), [y for _, y in X]))
    out = [(v, {u: M[k][1].predict(M[k][0].transform([x]))[0] for u, (x, _) in v.items()}) for k, v in E]
    ok = lambda v, p, u: p[u] == v[u][1]
    cut = [(v, p) for v, p in out if "cut" in v]; harm = [(v, p) for v, p in out if "harmless" in v and ok(v, p, "full")]
    print(f"TF-IDF {name}: full {np.mean([ok(v, p, 'full') for v, p in out]):.3f} | nowhere after cut {np.mean([ok(v, p, 'cut') for v, p in cut]):.3f} | before AND after {np.mean([ok(v, p, 'full') and ok(v, p, 'cut') for v, p in cut]):.3f} | false nowhere {np.mean([p['harmless'] == 'nowhere' for v, p in harm]):.3f} of {len(harm)}")
