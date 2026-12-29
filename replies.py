"""Test of the live check with the answers that were really filed later. No invented text.
usage: python replies.py MATTER.json TEXT_FOLDER ENV_FILE    adds the "saved" replies to web/MATTER.graph.json"""
import json, pathlib, re, sys
import graph, jev_scan

name, folder = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); M = json.load(open(name, encoding="utf-8")); out = graph.HERE / "web" / (name.stem + ".graph.json"); W = json.load(open(out, encoding="utf-8"))
T = open(folder / M["filed_reply"]["file"], encoding="utf-8").read(); T = " ".join(re.sub(r"Case \d:.*?Page \d+ of \d+\s+\d+", " ", T, flags=re.S).split())
G, key, spent = W["attacks"], graph.load_key(sys.argv[3]), [0, None]


def para(n):
    a = re.search(rf"(?<![\d¶:-]) {n}\. (?=[A-Z])", T); b = re.search(rf"(?<![\d¶:-]) {n + 1}\. (?=[A-Z])", T[a.end():])
    return re.sub(r"\s+", " ", T[a.end():a.end() + b.start()]).strip()


after = lambda text: graph.recheck(key, G, [text], spent)
W["saved"], LABEL = {}, {"empty": "Test: no reason", "false": "Test: false statement", "real": "Test: with a reason"}   # the test replies were written by a separate AI model
def save(i, label, text): r = after(text); W["saved"].setdefault(str(i), []).append({"label": label, "text": text, "after": {k: r[k] for k in ("state", "treat")}}); return r
for g in G:
    if not (n := M["filed_reply"]["para"].get(str(g["id"]))): continue
    text = para(n); r = save(g["id"], f"What {M['short']} filed later", text)
    print(g["id"], g["state"], "->", r["state"][g["id"]], {k: round(v, 2) for k, v in r["treat"][g["id"]].items()}, "|", text.split("ANSWER:")[-1].strip()[:70])
for x in M.get("filed_text", []): print(x["gap"], x["label"], "->", save(x["gap"], x["label"], x["text"])["state"][x["gap"]])
for x in json.load(open(graph.HERE / M["test_replies"], encoding="utf-8")) if "test_replies" in M else []:
    if x["kind"] in LABEL: save(x["gap"], LABEL[x["kind"]], x["text"])
for n in (45, 47):   # control: a filed answer about something else must change nothing
    r = after(para(n)); print("control", n, "changed:", [g["id"] for g in G if r["state"][g["id"]] != g["state"]], "|", para(n)[:80])
W.pop("replies", None)
for k in ("title", "court", "side", "short", "ask", "ground", "claims", "sources", "reveal"): W[k] = M[k]
json.dump(W, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(f"${spent[0] * jev_scan.PRICE:.4f}")
