"""Experiment 1, scored as fixed in WEIGHT_EDIT_DESIGN.md. AUC inside each witness, pooled by number of positives. Probes are fitted on the other witnesses only.
usage: python probe_score.py UNITS.json OUT.npz"""
import json, sys
import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = json.load(open(sys.argv[1], encoding="utf-8")); Z = np.load(sys.argv[2]); y = np.array([r["y"] for r in R]); w = np.array([r["witness"] for r in R]); TEST = ("batten", "ellison", "meadows")


def auc(s, y): return (rankdata(s)[y == 1].mean() - (sum(y == 1) + 1) / 2) / sum(y == 0)
def each(s, ix=None):
    ix = np.arange(len(y)) if ix is None else ix; out = []
    for t in TEST: k = ix[(w[ix] == t) & (y[ix] >= 0)]; out.append((auc(s[k], y[k]), sum(y[k] == 1)))
    return [a for a, _ in out] + [sum(a * n for a, n in out) / sum(n for _, n in out)]


def held_out(X, model):
    s = np.zeros(len(y))
    for t in TEST: tr = (w != t) & (y >= 0); te = w == t; s[te] = model().fit(X[tr], y[tr]).decision_function(X[te])
    return s


lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, class_weight="balanced", max_iter=3000))
S = {"prompt 'use'": Z["use"], "prompt 'matter'": Z["matter"], "Jev": np.array([r["jev"] for r in R])}
best = max(("use", "matter"), key=lambda k: each(Z[k])[-1]); S["hidden probe"] = held_out(Z["h_" + best], lr)
X = TruncatedSVD(50, random_state=0).fit_transform(TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2).fit_transform([r["text"] for r in R])); S["word probe"] = held_out(X, lr)
class Mean:   # direction = mean of cited - mean of the rest; no fit beyond that
    def fit(self, X, y): self.m, self.s = X.mean(0), X.std(0) + 1e-6; Q = (X - self.m) / self.s; self.d = Q[y == 1].mean(0) - Q[y == 0].mean(0); return self
    def decision_function(self, X): return (X - self.m) / self.s @ self.d
S["hidden probe, mean direction"] = held_out(Z["h_" + best], Mean)
print("best prompt:", best); print(f"{'':30}", *TEST, "pooled")
for k, v in S.items(): print(f"{k:30}", *(f"{a:.3f}" for a in each(v)))
rng = np.random.default_rng(0); blocks = [k[i:i + 20] for t in TEST for k in [np.where(w == t)[0]] for i in range(0, len(k), 20)]; D = {}
for _ in range(2000):
    ix = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
    if any(sum((w[ix] == t) & (y[ix] == 1)) == 0 for t in TEST): continue
    e = {k: each(v, ix)[-1] for k, v in S.items()}
    for a, b in (("hidden probe", f"prompt '{best}'"), ("hidden probe", "word probe"), ("hidden probe", "Jev"), (f"prompt '{best}'", "Jev")): D.setdefault((a, b), []).append(e[a] - e[b])
for (a, b), d in D.items(): print(f"{a} minus {b}: {each(S[a])[-1] - each(S[b])[-1]:+.3f}  95% {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f}")
