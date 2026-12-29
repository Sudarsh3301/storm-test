"""Builds the last step of the page ("What happened") from the blind check, so that no label is written by hand.
usage: python reveal.py MATTER.json CHECK.json     CHECK = [{method, rank, used, para, reply}]"""
import json, sys

M = json.load(open(sys.argv[1], encoding="utf-8")); C = {r["rank"]: r for r in json.load(open(sys.argv[2], encoding="utf-8")) if r["method"] == "new"}
USED = {"yes": ("The other side used it", "open"), "partly": ("The other side used part of it", "mentioned"), "no": ("The other side did not use it", "none")}
SAID = {"admitted": f"{M['short']} then admitted it.", "not material": f"{M['short']} said that it was not material.", "substantive objection": f"{M['short']} objected.", "none": ""}
G = {str(n): {"label": USED[r["used"]][0], "g": USED[r["used"]][1], "html": f"{USED[r['used']][0]}, in ¶{r['para']} of its facts. {SAID[r['reply'] or 'none'] if r['used'] == 'yes' else ''}" if r["para"] else "The other side did not use this fact in these papers."} for n, r in C.items()}
yes = [r for r in C.values() if r["used"] == "yes"]; part = sum(r["used"] == "partly" for r in C.values()); adm = sum(r["reply"] == "admitted" for r in yes)
M["reveal"].update(gaps=G, say=f"The other side used {len(yes)} of these {len(C)} facts, and part of {part} more. {M['short']} admitted {adm} of the {len(yes)}.")
M["filed_reply"]["para"] = {str(n): r["para"] for n, r in C.items() if r["para"]}
json.dump(M, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(M["reveal"]["say"])
