"""Floor scores on the DEV split, CPU only: most common answer, need text only, and TF-IDF on the closest sentences.
usage: python baselines_cpu.py"""
import collections, json, pathlib, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

D = pathlib.Path(__file__).parent.parent / "data"
load = lambda n: [json.loads(l) for l in open(D / f"{n}.jsonl", encoding="utf-8")]
tr, dv, cut = load("rows_train"), load("rows_dev"), load("vanish_dev")
y = [r["label"] for r in dv]
acc = lambda p, t: float(np.mean([a == b for a, b in zip(p, t)]))
top = collections.Counter(r["label"] for r in tr).most_common(1)[0][0]
per = {k: collections.Counter(r["label"] for r in tr if r["key"] == k).most_common(1)[0][0] for k in {r["key"] for r in tr}}
print("most common answer", round(acc([top] * len(dv), y), 3))
print("need text only    ", round(acc([per[r["key"]] for r in dv], y), 3))

# One query per need: the need text plus the training sentences that were marked as its evidence.
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=60000)
vec.fit([s for r in {r["doc"]: r for r in tr}.values() for s in r["spans"]])
Q = {k: vec.transform([" ".join([next(r["need"] for r in tr if r["key"] == k)] + [r["spans"][i] for r in tr if r["key"] == k for i in r["evidence"]])]) for k in per}
def closest(r, k=5):
    return np.asarray((vec.transform(r["spans"]) @ Q[r["key"]].T).todense()).ravel().argsort()[::-1][:k]
marked = [r for r in dv if r["evidence"]]
for k in (3, 5, 10):
    print(f"closest {k:2d} sentences hold at least one marked sentence: {np.mean([bool(set(closest(r, k)) & set(r['evidence'])) for r in marked]):.3f}")
text = lambda R: [" ".join(r["spans"][i] for i in sorted(closest(r))) for r in R]
pred, pcut = np.empty(len(dv), object), np.empty(len(cut), object)
for k in per:
    rt = [r for r in tr if r["key"] == k]; v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    m = LogisticRegression(C=10, max_iter=2000, class_weight="balanced").fit(v2.fit_transform(text(rt)), [r["label"] for r in rt])
    for R, out in ((dv, pred), (cut, pcut)):
        ix = [i for i, r in enumerate(R) if r["key"] == k]
        if ix: out[ix] = m.predict(v2.transform(text([R[i] for i in ix])))
print("TF-IDF            ", round(acc(pred, y), 3), "macro F1", round(f1_score(y, list(pred), average="macro"), 3))
print("Vanishing Test: says 'nowhere' after the evidence is deleted:", round(acc(pcut, ["nowhere"] * len(cut)), 3), "of", len(cut))
