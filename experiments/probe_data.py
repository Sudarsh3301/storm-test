"""Units and labels for the weight-edit experiment: depositions only. y = 1 cited by the other side (Doc. 44 or 42), 0 not cited, -1 next to a cited unit (not scored).
usage: python probe_data.py UNITS.json TEXT_FOLDER OUT.json"""
import json, pathlib, re, sys
import cited_test as C, graph

folder = pathlib.Path(sys.argv[2]); U = [u for u in json.load(open(sys.argv[1], encoding="utf-8")) if "deposition" in u["file"]]
D = {k: C.pages(folder / (v + ".txt")) for k, v in C.DEPO.items()}; G = [C.grams(u["text"]) for u in U]
T = open(next(folder.glob("42-0*")), encoding="utf-8").read(); T = " ".join(re.sub(r"Case \d:.*?Page \d+ of \d+\s+\d+", " ", T, flags=re.S).split())
cited = [(None, w) for w in []]
for m in re.finditer(r"(?<!\) )\b(Batten|Richards|Ellison|Lyons|Meadows) Dep\w*\.? ?((?:\d+:\d+(?:-(?:\d+:)?\d+)?(?:, )?)+)", T):
    words = []
    for p, a, q, b in re.findall(r"(\d+):(\d+)(?:-(?:(\d+):)?(\d+))?", m[2]):
        p, a, q, b = int(p), int(a), int(q or p), int(b or a)
        for n in range(p, q + 1): words.append(" ".join(D[m[1]].get(n, [])[(a - 1 if n == p else 0):(b if n == q else 25)]))
    cited.append(words)
F = [f["cited"] for f in C.facts(folder)]; print(len(F), "facts,", len(cited), "citations in the opposition")


def match(words):
    c = set().union(*map(C.grams, words)); return {i for i, g in enumerate(G) if len(g) >= 4 and (len(g & c) >= .5 * len(g) or len(g & c) >= .6 * max(1, len(c)))}


a = set().union(*map(match, F)); b = set().union(*map(match, cited)); pos = a | b
near = {i + d for i in pos for d in (-1, 1) if 0 <= i + d < len(U) and U[i + d]["file"] == U[i]["file"]} - pos
about = "\n".join("- " + h["text"] for h in graph.headings(next(folder.glob("31-0*"))))
R = [{"text": u["text"], "witness": u["file"].split("-")[-1][:-4], "line": u["line"], "y": 1 if i in pos else -1 if i in near else 0, "about": about, "jev": 1 - u["danger"]["left_out_neutral"]} for i, u in enumerate(U)]
json.dump(R, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False)
print(len(R), "units |", {w: (sum(r["witness"] == w for r in R), sum(r["witness"] == w and r["y"] == 1 for r in R)) for w in dict.fromkeys(r["witness"] for r in R)}, "| from list", len(a), "| added by brief", len(b - a), "| not scored", len(near))
