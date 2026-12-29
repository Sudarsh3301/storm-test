"""Weight arithmetic, no training: weights = base + a * (Kev - base) + b * (Instinct - base).
Read as Instinct (yes / no score) or as Kev (its decision head).   WSL, GPU: ~/afm/.venv/bin/python merge_test.py instinct|kev OUT.json [full] a,b a,b ...
data/merge_units.json = [{"text", "about"}]: about = the headings of the brief"""
import glob, json, pathlib, re, sys, time
import torch
from safetensors import safe_open

A = pathlib.Path.home() / "afm"; D = pathlib.Path(__file__).parent.parent / "data"
one = lambda p: safe_open(glob.glob(str(p))[0], "pt")
BASE, INST, KEV = one(A / "hf/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/*/model*.safetensors"), one(A / "models/instinct-0.8b/model*.safetensors"), one(A / "hf/hub/models--jaredpalmer--kev-0.8b/snapshots/*/adapter_model.safetensors")
SCALE = 32 / 16; short = lambda k: re.search(r"(layers\.\d+\..*|embed_tokens.*|norm\.weight)$", k)[1]
B = {short(k): k for k in BASE.keys() if "language_model" in k}; L = {short(k).replace(".lora_A.weight", ""): k for k in KEV.keys() if k.endswith("lora_A.weight")}


def weight(k, a, b):
    w = BASE.get_tensor(B[k]).cuda().float(); out = w.clone()
    if b: out += b * (INST.get_tensor(B[k]).cuda().float() - w)
    if a and (m := k.removesuffix(".weight")) in L: x = L[m]; out += a * SCALE * KEV.get_tensor(x.replace("lora_A", "lora_B")).cuda().float() @ KEV.get_tensor(x).cuda().float()
    return out


def write(lm, a, b):
    n = 0
    with torch.no_grad():
        for k, p in lm.named_parameters():
            if re.search(r"visual|lm_head", k): continue
            p.copy_(weight(short(k), a, b)); n += 1
    assert n == len(B) or n >= 300, (n, len(B))


def compare():
    dk = di = dot = w2 = 0
    for m, _ in L.items():
        k = m + ".weight"; w = weight(k, 0, 0); x, y = weight(k, 1, 0) - w, weight(k, 0, 1) - w; dk += (x * x).sum(); di += (y * y).sum(); dot += (x * y).sum(); w2 += (w * w).sum()
    print(f"size of change against the base: Kev {(dk / w2).sqrt():.4f}, Instinct {(di / w2).sqrt():.4f} | same direction (cosine) {dot / (dk * di).sqrt():.4f}", flush=True)


def instinct(R):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = A / "models/instinct-0.8b"; tok = AutoTokenizer.from_pretrained(path, padding_side="left"); net = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    system = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    ask = "Given the arguments of a legal brief, judge if the testimony is a fact that matters to this dispute and that the other side could use against the brief"
    ids = lambda ws: sorted({e[0] for w in ws for s in (w, " " + w) for e in [tok.encode(s, add_special_tokens=False)] if len(e) == 1}); Y, N = ids(["yes", "Yes"]), ids(["no", "No"])
    T = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": f"<Instruct>: {ask}\n<Query>: {r['about']}\n<Document>: {r['text']}"}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in R]
    order = sorted(range(len(R)), key=lambda i: len(T[i]))

    def run():
        out = [0.0] * len(R)
        with torch.no_grad():
            for i in range(0, len(R), 16):
                ix = order[i:i + 16]; e = tok([T[j] for j in ix], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); z = net(**e, logits_to_keep=1).logits[:, -1].float()
                for j, s in zip(ix, (z[:, Y].logsumexp(-1) - z[:, N].logsumexp(-1)).tolist()): out[j] = s
        return out
    return net, run


def kev(R):
    from kev.checkpoint import LoadOptions
    from kev.predictors import LocalPredictor
    from kev.suite import SERVING_CONTEXT
    pred = LocalPredictor("jaredpalmer/kev-0.8b", "cuda", LoadOptions(dtype=torch.bfloat16), context=SERVING_CONTEXT); torch.backends.cuda.enable_flash_sdp(True); torch.backends.cuda.enable_mem_efficient_sdp(True)
    Q = {"type": "choice", "src": "x", "label": "none", "instructions": "Does this testimony matter to the dispute, and which side does it help?", "criteria": {"other": "It matters, and it helps the other side", "brief": "It matters, and it helps the side that wrote the brief", "none": "It does not matter to the dispute"}}

    def run(): return [1 - pred({"state": f"The brief argues:\n{r['about']}\n\nTestimony:\n{r['text']}", "questions": {"q": Q}})["probabilities"]["q"]["none"] for r in R]
    return pred.model.lm, run


if __name__ == "__main__":
    who, out, rest = sys.argv[1], D / sys.argv[2], sys.argv[3:]; R = json.load(open(D / "merge_units.json", encoding="utf-8"))
    if rest[0] != "full": R = [r for r in R if r["small"]]
    else: rest = rest[1:]
    if who == "instinct": compare()
    lm, run = globals()[who](R); have = json.load(open(out)) if out.exists() else {}
    t = time.time(); have["untouched"] = run(); print("untouched", f"{time.time() - t:.0f}s", flush=True)
    for s in rest:
        a, b = map(float, s.split(",")); write(lm, a, b); t = time.time(); have[s] = run(); json.dump(have, open(out, "w")); print(s, f"{time.time() - t:.0f}s", "biggest difference from untouched", round(max(abs(x - y) for x, y in zip(have[s], have["untouched"])), 3), flush=True)
