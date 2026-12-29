"""Download FineCat-NLI-L and check it on 3 sentence pairs, CPU only.
usage (WSL): HF_HOME=~/afm/hf ~/afm/.venv/bin/python get_model.py"""
import os, pathlib
from huggingface_hub import HfApi, snapshot_download

M = "dleemiller/finecat-nli-l"
info = HfApi().model_info(M, files_metadata=True)
print("revision", info.sha, "| licence", (info.card_data or {}).get("license"), "| gated", info.gated)
keep = ["*.json", "*.safetensors", "*.md", "*.txt"]
path = snapshot_download(M, revision=info.sha, allow_patterns=keep)
for f in sorted(pathlib.Path(path).rglob("*")):
    if f.is_file(): print(f"  {f.relative_to(path)}  {f.stat().st_size / 1e6:.1f} MB")

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(path); net = AutoModelForSequenceClassification.from_pretrained(path).eval()
print("labels", net.config.id2label, "| max tokens", net.config.max_position_embeddings, "| parameters", f"{sum(p.numel() for p in net.parameters()) / 1e6:.0f}M")
text = "The Receiving Party shall return all Confidential Information within ten days of termination."
want = [("The Receiving Party must return confidential information when the agreement ends.", "entail"),
        ("The Receiving Party may keep confidential information after the agreement ends.", "contra"),
        ("The Receiving Party may not solicit employees of the Disclosing Party.", "neutral")]
with torch.no_grad():
    p = net(**tok([text] * 3, [w for w, _ in want], return_tensors="pt", padding=True)).logits.softmax(-1)
for (w, expect), row in zip(want, p):
    got = net.config.id2label[int(row.argmax())]
    print(f"  {got:14s} {row.max():.3f}  expected {expect:8s} {'ok' if got.lower().startswith(expect[:6]) else 'DIFFERENT'} | {w}")
