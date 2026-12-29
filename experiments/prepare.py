"""ContractNLI -> flat rows, plus Vanishing Test pairs (the evidence is deleted, so the right answer becomes "nowhere").
usage: python prepare.py    writes data/rows_{split}.jsonl and data/vanish_{split}.jsonl"""
import collections, json, pathlib

D = pathlib.Path(__file__).parent.parent / "data"
ROOT = next(D.rglob("train.json")).parent
LABEL = {"Entailment": "present", "Contradiction": "contradicted", "NotMentioned": "nowhere"}


def rows(split):
    raw = json.loads((ROOT / f"{split}.json").read_text(encoding="utf-8"))
    for doc in raw["documents"]:
        spans = [" ".join(doc["text"][a:b].split()) for a, b in doc["spans"]]
        for key, ann in doc["annotation_sets"][0]["annotations"].items():
            yield {"id": f"{doc['id']}/{key}", "doc": doc["id"], "need": raw["labels"][key]["hypothesis"], "key": key,
                   "label": LABEL[ann["choice"]], "evidence": sorted(ann["spans"]), "spans": spans}


def vanish(row):
    """Same contract without its evidence spans. Only for rows whose evidence was marked."""
    gone = set(row["evidence"])
    return {**row, "id": row["id"] + "/cut", "label": "nowhere", "was": row["label"], "evidence": [],
            "spans": [s for i, s in enumerate(row["spans"]) if i not in gone]}


if __name__ == "__main__":
    docs = {}
    for split in ("train", "dev", "test"):
        R = list(rows(split)); V = [vanish(r) for r in R if r["evidence"]]
        docs[split] = {r["doc"] for r in R}
        for name, data in (("rows", R), ("vanish", V)):
            with open(D / f"{name}_{split}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
        assert all(r["evidence"] == [] for r in R if r["label"] == "nowhere")
        assert all(len(v["spans"]) < len(r["spans"]) for v, r in zip(V, (r for r in R if r["evidence"])))
        words = sorted(sum(len(s.split()) for s in r["spans"]) for r in R)
        print(split, len(docs[split]), "contracts", len(R), "rows", dict(collections.Counter(r["label"] for r in R)),
              "| vanish pairs", len(V), "| words median", words[len(words) // 2], "max", words[-1])
        print("  evidence rows without marked spans:", sum(r["label"] != "nowhere" and not r["evidence"] for r in R))
    assert not (docs["train"] & docs["test"] or docs["train"] & docs["dev"] or docs["dev"] & docs["test"])
