"""NLI as the tagger. stated = the brief entails the testimony. against = the testimony contradicts a sentence of the brief.
usage: python nli_test.py UNITS.json BRIEF.txt+MORE.txt OUT.json REPO ONNX_FILE     CPU
       (WSL, GPU) the same with REPO = dleemiller--finecat-nli-l and ONNX_FILE = gpu"""
import json, os, re, sys, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import jev_scan, storm

U = json.load(open(sys.argv[1], encoding="utf-8")); briefs = sys.argv[2].split("+"); repo, onnx = sys.argv[4:6]
P = [p["text"] for b in briefs for p in storm.passages(b)]; H = [s for t in P for s in jev_scan.sentences(t) if len(s.split()) >= 8]
vec = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(P + [u["text"] for u in U]); X = vec.transform([u["text"] for u in U])
near = lambda T, k: np.argsort(-(X @ vec.transform(T).T).toarray(), 1)[:, :k]
pairs = [(P[j], u["text"], i, "stated") for i, (u, J) in enumerate(zip(U, near(P, 2))) for j in J] + [(u["text"], H[j], i, "against") for i, (u, J) in enumerate(zip(U, near(H, 3))) for j in J]


def cpu():
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json")); tok.enable_truncation(400, strategy="longest_first"); cfg = json.load(open(hf_hub_download(repo, "config.json"))); lab = {v.lower(): int(k) for k, v in cfg["id2label"].items()}
    so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count(); net = ort.InferenceSession(hf_hub_download(repo, onnx), so); names = {i.name for i in net.get_inputs()}
    E = tok.encode_batch([(a, b) for a, b, *_ in pairs]); order = sorted(range(len(E)), key=lambda i: len(E[i].ids)); out = np.zeros((len(E), 3)); t = time.time()
    for a in range(0, len(E), 16):
        ix = order[a:a + 16]; m = max(len(E[i].ids) for i in ix); f = lambda k, pad: np.array([getattr(E[i], k) + [pad] * (m - len(E[i].ids)) for i in ix], dtype=np.int64)
        feed = {"input_ids": f("ids", cfg.get("pad_token_id") or 0), "attention_mask": f("attention_mask", 0), "token_type_ids": f("type_ids", 0)}
        z = net.run(None, {k: v for k, v in feed.items() if k in names})[0]; z = np.exp(z - z.max(1, keepdims=True)); out[ix] = z / z.sum(1, keepdims=True)
        if a % 1600 == 0: print(a, len(E), round(time.time() - t), "s", flush=True)
    return out, lab


def gpu():
    import first_check
    P = first_check.nli([{"text": a, "need": b} for a, b, *_ in pairs], repo, 1024)
    return np.array([[p["present"], p["contradicted"], p["nowhere"]] for p in P]), {"entailment": 0, "contradiction": 1}


out, lab = gpu() if onnx == "gpu" else cpu()
R = [{"stated": 0.0, "against": 0.0, "supports": 0.0, "denied": 0.0} for _ in U]
for (a, b, i, k), p in zip(pairs, out):
    e, c = p[lab["entailment"]], p[lab["contradiction"]]; x, y = ("stated", "denied") if k == "stated" else ("supports", "against")
    R[i][x] = max(R[i][x], float(e)); R[i][y] = max(R[i][y], float(c))
json.dump(R, open(sys.argv[3], "w")); print("done")
