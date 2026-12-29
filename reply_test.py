"""Does the live check catch bad replies?   usage: python reply_test.py REPLIES.json MATTER.json ENV_FILE
REPLIES = [{gap, kind, text}]: empty and copied must not close the gap, false must show a conflict, real must close it."""
import collections, json, pathlib, sys
import graph, jev_scan

R = json.load(open(sys.argv[1], encoding="utf-8")); G = json.load(open(graph.HERE / "web" / (pathlib.Path(sys.argv[2]).stem + ".graph.json"), encoding="utf-8"))["attacks"]
key, spent, N, other = graph.load_key(sys.argv[3]), [0, None], collections.defaultdict(collections.Counter), collections.Counter()
for r in R:
    a = graph.recheck(key, G, [r["text"]], spent); s = a["state"][r["gap"]]; N[r["kind"]][s] += 1
    other.update(a["state"][g["id"]] for g in G if g["id"] != r["gap"] and a["state"][g["id"]] != g["state"])
    w = a["why"].get(r["gap"]); print(f'{r["gap"]:2} {r["kind"]:7} {s:10}', {k: round(v, 2) for k, v in a["treat"][r["gap"]].items()}, w and {k: round(v, 2) for q in w.values() for k, v in q.items()}, "|", r["text"][:90])
print({k: dict(v) for k, v in N.items()}, "| other gaps that changed:", dict(other), f"| ${spent[0] * jev_scan.PRICE:.4f}")
