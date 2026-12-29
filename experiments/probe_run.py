"""One pass of the unedited Instinct with 2 fixed prompts. Saves the score and the input of layer 21's MLP down_proj at the last token.
WSL, GPU: ~/afm/.venv/bin/python probe_run.py"""
import json, pathlib, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

D = pathlib.Path(__file__).parent.parent / "data"; LAYER = 21; path = pathlib.Path.home() / "afm/models/instinct-0.8b"
ASK = {"use": "Given the arguments of a legal brief, judge if the testimony is a fact that matters to this dispute and that the other side could use against the brief",
       "matter": "Given the arguments of a legal brief, judge if the testimony is important to this dispute"}
SYSTEM = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
tok = AutoTokenizer.from_pretrained(path, padding_side="left"); net = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
layers = next(m for n, m in net.named_modules() if n.endswith("layers")); seen = {}
layers[LAYER].mlp.down_proj.register_forward_pre_hook(lambda m, x: seen.__setitem__("h", x[0][:, -1].float().cpu().numpy()))
ids = lambda ws: sorted({e[0] for w in ws for s in (w, " " + w) for e in [tok.encode(s, add_special_tokens=False)] if len(e) == 1}); Y, N = ids(["yes", "Yes"]), ids(["no", "No"])


def run(T, size=16):
    order = sorted(range(len(T)), key=lambda i: len(T[i])); s, H, t = np.zeros(len(T)), None, time.time()
    with torch.no_grad():
        for a in range(0, len(T), size):
            ix = order[a:a + size]; e = tok([T[i] for i in ix], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); z = net(**e, logits_to_keep=1).logits[:, -1].float()
            if H is None: H = np.zeros((len(T), seen["h"].shape[1]), np.float32)
            s[ix] = (z[:, Y].logsumexp(-1) - z[:, N].logsumexp(-1)).cpu().numpy(); H[ix] = seen["h"]
            if a == 96: print("first 112 units:", round(time.time() - t, 1), "s", flush=True)
    print(len(T), "units", round(time.time() - t), "s", flush=True); return s, H


if __name__ == "__main__":
    R = json.load(open(D / "probe_units.json", encoding="utf-8")); out = {}
    for k, ask in ASK.items():
        T = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"<Instruct>: {ask}\n<Query>: {r['about']}\n<Document>: {r['text']}"}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in R]
        out[k], out["h_" + k] = run(T); one = run(T[:24], 1)[0]; print(k, "batch of 1 against batch of 16, biggest difference", round(float(abs(one - out[k][:24]).max()), 3), flush=True)
    np.savez_compressed(D / "probe_out.npz", **out); print("finished; peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
