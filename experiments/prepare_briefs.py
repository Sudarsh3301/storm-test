"""BriefMe (Woo et al. 2025, CC-BY) -> small file with the argument tree and section texts of the parties' briefs (no amicus briefs).
usage: curl -L https://huggingface.co/datasets/jw4202/BriefMe/resolve/main/preprocessed.jsonl | python prepare_briefs.py    (reads 1.07 GB, keeps about 1%)
Writes data/briefs_dev.jsonl and data/briefs_test.jsonl, split by case. The test file stays unused until the final run."""
import ast, hashlib, json, pathlib, re, sys

D = pathlib.Path(__file__).parent.parent / "data"
lit = lambda x: ast.literal_eval(x) if isinstance(x, str) else x
def clean(t): return re.sub(r"\s+", " ", re.sub(r"(?<=[a-z])- (?=[a-z])", "", str(t or ""))).strip()
def point(h): return re.sub(r"^\(?([IVXLC]+|[A-Z]|[0-9]+|[a-z]|[ivx]+)[.)]\s+", "", clean(h))   # heading without its number


def brief(r):
    if re.search(r"amic[iu]", re.sub(r"\s+", " ", str(r["text"])[:6000])[:2500], re.I): return None
    tree, sec = lit(r["arg_structure"]), lit(r["sections_final"])
    if not tree or not sec or len(tree) != len(sec) or any(n["header"] != s["section_header"] for n, s in zip(tree, sec)): return None
    P = []
    for n, s in zip(tree, sec):
        h, t = clean(n["header"]), clean(s["original_text"])
        P.append({"head": h, "point": point(h), "parent": n["parent"], "children": n["children"], "text": t[len(h):].strip() if t.lower().startswith(h.lower()) else t})
    return {"file": r["filename"], "case": str(r["docket_num"]), "parts": P}


if __name__ == "__main__":
    out, n = {"dev": [], "test": []}, 0
    for line in sys.stdin.buffer:
        try: r = json.loads(line)
        except ValueError: continue
        n += 1; b = brief(r)
        # a usable brief has at least 4 bottom-level points that each carry 100+ words of their own
        if b and sum(not p["children"] and len(p["text"].split()) >= 100 for p in b["parts"]) >= 4:
            out["dev" if int(hashlib.md5(b["case"].encode()).hexdigest(), 16) % 10 < 4 else "test"].append(b)
    for k, R in out.items():
        with open(D / f"briefs_{k}.jsonl", "w", encoding="utf-8") as f: f.writelines(json.dumps(b, ensure_ascii=False) + "\n" for b in R)
        print(k, len(R), "briefs", len({b["case"] for b in R}), "cases")
    print("read", n); assert not {b["case"] for b in out["dev"]} & {b["case"] for b in out["test"]}
