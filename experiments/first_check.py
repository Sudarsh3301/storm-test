"""Untuned models on the DEV split. Each model sees the 5 sentences closest to the need, in 3 versions of the contract:
full = as signed | cut = marked evidence deleted (right answer: nowhere) | harmless = other close sentences deleted (right answer: unchanged)
usage: python first_check.py inputs                          (Windows python, CPU)
       ~/afm/.venv/bin/python first_check.py finecat|deberta|kev [N]  (WSL, GPU; N = only the first N rows)
       python first_check.py score"""
import collections, json, pathlib, sys, time

D = pathlib.Path(__file__).parent.parent / "data"
load = lambda n: [json.loads(l) for l in open(D / f"{n}.jsonl", encoding="utf-8")]
def save(n, R):
    with open(D / f"{n}.jsonl", "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in R)
LABELS = ["present", "contradicted", "nowhere"]


def inputs():
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    tr, dv = load("rows_train"), load("rows_dev")
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=60000)
    vec.fit([s for r in {r["doc"]: r for r in tr}.values() for s in r["spans"]])
    Q = {k: vec.transform([" ".join([next(r["need"] for r in tr if r["key"] == k)] + [r["spans"][i] for r in tr if r["key"] == k for i in r["evidence"]])]) for k in {r["key"] for r in tr}}
    out = []
    for r in dv:
        order = [int(i) for i in np.asarray((vec.transform(r["spans"]) @ Q[r["key"]].T).todense()).ravel().argsort()[::-1]]
        ev = set(r["evidence"]); other = [i for i in order[:5] if i not in ev]
        versions = {"full": set()}
        if ev: versions["cut"] = ev
        if ev & set(order[:5]) and other: versions["harmless"] = set(other[:len(ev)])
        for v, gone in versions.items():
            keep = sorted([i for i in order if i not in gone][:5])
            assert not (v == "cut" and ev & set(keep)) and not (v == "harmless" and gone & set(keep))
            out.append({"id": r["id"], "v": v, "need": r["need"], "text": "\n".join(r["spans"][i] for i in keep), "right": "nowhere" if v == "cut" else r["label"]})
    save("inputs_dev", out); print(collections.Counter(r["v"] for r in out))


def nli(R, repo, limit):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = next(pathlib.Path.home().glob(f"afm/hf/hub/models--{repo}/snapshots/*"))
    tok = AutoTokenizer.from_pretrained(path); net = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    name = {"entailment": "present", "contradiction": "contradicted", "neutral": "nowhere"}
    order = sorted(range(len(R)), key=lambda i: len(R[i]["text"])); P = [None] * len(R)
    print("rows cut to fit", limit, "tokens:", sum(len(x) > limit for x in tok([r["text"] for r in R], [r["need"] for r in R])["input_ids"]), "| labels", net.config.id2label)
    with torch.no_grad():
        for a in range(0, len(R), 8):
            ix = order[a:a + 8]
            x = tok([R[i]["text"] for i in ix], [R[i]["need"] for i in ix], return_tensors="pt", padding=True, truncation="only_first", max_length=limit).to(dev)
            for i, p in zip(ix, net(**x).logits.float().softmax(-1).tolist()): P[i] = {name[net.config.id2label[j]]: v for j, v in enumerate(p)}
    return P


finecat = lambda R: nli(R, "dleemiller--finecat-nli-l", 2048)
deberta = lambda R: nli(R, "cross-encoder--nli-deberta-v3-base", 512)


def kev(R, source="contract"):
    import torch
    from kev.checkpoint import LoadOptions
    from kev.predictors import LocalPredictor
    from kev.suite import SERVING_CONTEXT
    pred = LocalPredictor("jaredpalmer/kev-0.8b", "cuda", LoadOptions(dtype=torch.bfloat16), context=SERVING_CONTEXT)
    torch.backends.cuda.enable_flash_sdp(True); torch.backends.cuda.enable_mem_efficient_sdp(True)
    P = []  # label: the loader requires one; it is the same for every row, so the right answer never enters the model
    for n, r in enumerate(R):
        q = {"type": "choice", "src": "x", "label": "nowhere", "instructions": f"Statement: {r['need']}\nWhat do these {source} sentences say about the statement?",
             "criteria": {"present": "The sentences say that the statement is true", "contradicted": "The sentences say the opposite of the statement", "nowhere": "The sentences do not say if the statement is true or false"}}
        P.append(pred({"state": r["text"], "questions": {"q": q}})["probabilities"]["q"])
        if n % 300 == 0: print(n, flush=True)
    return P


def score():
    R = load("inputs_dev"); by = {(r["id"], r["v"]): i for i, r in enumerate(R)}
    for m in ("finecat", "deberta", "kev"):
        if not (D / f"pred_{m}.jsonl").exists(): continue
        P = load(f"pred_{m}"); assert len(P) == len(R)
        a = [max(LABELS, key=p.get) for p in P]; ok = [x == r["right"] for x, r in zip(a, R)]
        full = [i for i, r in enumerate(R) if r["v"] == "full"]; cut = [i for i, r in enumerate(R) if r["v"] == "cut"]; harm = [i for i, r in enumerate(R) if r["v"] == "harmless"]
        f1 = []
        for l in LABELS:
            tp = sum(a[i] == l == R[i]["right"] for i in full); f1.append(2 * tp / max(1, sum(a[i] == l for i in full) + sum(R[i]["right"] == l for i in full)))
        seen = [i for i in cut if ok[by[R[i]["id"], "full"]]]; kept = [i for i in harm if ok[by[R[i]["id"], "full"]]]
        print(f"{m}: right on full {sum(ok[i] for i in full) / len(full):.3f} (macro F1 {sum(f1) / 3:.3f}; F1 {dict(zip(LABELS, (round(x, 2) for x in f1)))})")
        print(f"  cut: says nowhere {sum(ok[i] for i in cut) / len(cut):.3f} of {len(cut)} | right before AND after {sum(ok[i] for i in seen) / len(cut):.3f} | of the {len(seen)} right before, noticed {sum(ok[i] for i in seen) / max(1, len(seen)):.3f}")
        print(f"  harmless cut: of {len(kept)} right before, wrongly says nowhere {sum(a[i] == 'nowhere' for i in kept) / max(1, len(kept)):.3f}")
        print("  answers on full (right -> said):", dict(collections.Counter(f"{R[i]['right']}->{a[i]}" for i in full)))


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("inputs", "score"): globals()[what]()
    else:
        R = load("inputs_dev"); n = int(sys.argv[2]) if len(sys.argv) > 2 else None; R = R[:n]
        import torch
        t = time.time(); P = globals()[what](R)
        assert all(abs(sum(p.values()) - 1) < 1e-2 and set(p) == set(LABELS) for p in P)
        print(f"{what}: {len(R)} rows in {time.time() - t:.0f}s including load, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
        if n: print([(r["right"], max(p, key=p.get)) for r, p in zip(R, P)])
        else: save(f"pred_{what}", P)
