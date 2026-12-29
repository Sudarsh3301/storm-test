"""Real labels, nothing written by hand: the opponent's own list of facts cites deposition pages and lines.
Question: how many of its facts are in the top part of our ranking?   usage: python cited_test.py SCAN.json TEXT_FOLDER"""
import json, pathlib, random, re, sys
import jev_scan, storm

DEPO = {"Batten": "33-deposition-batten", "Richards": "34-deposition-richards", "Ellison": "35-deposition-ellison", "Lyons": "36-deposition-lyon", "Meadows": "37-deposition-meadows"}
FURN = re.compile(r"Page \d+\s*of|Preserving The Record|Court Reporting|^\W*(?:\w?\d\w{0,2}|\w{1,2})\W*$|Direct by|Cross by")
tok = lambda t: re.findall(r"[a-z]{2,}", t.lower())


def pages(path):
    P, cur = {}, None
    for l in open(path, encoding="utf-8", errors="replace").read().split("\n"):
        l = l.strip()
        if m := re.search(r"Page (\d+)\s*of", l): cur = P.setdefault(int(m[1]), []); continue
        short = re.fullmatch(r"(?:\d+\s+)?[AQ02]?\s*(?:No|Yes|Okay|Right|Correct)\W*", l)
        if cur is not None and l and (short or not FURN.search(l)): cur.append(re.sub(r"^\d{1,2}\s+(?=\S)", "", l))
    return P


def facts(folder):
    T = open(next(folder.glob("44-0*")), encoding="utf-8").read(); T = " ".join(re.sub(r"Case \d:.*?Page \d+ of \d+\s+\d+", " ", T, flags=re.S).split()); T = T[T.index("1. Matthew Batten"):]
    D = {k: pages(folder / (v + ".txt")) for k, v in DEPO.items()}; out = []
    for m in re.finditer(r"(?:^| )(\d{1,2})\. (?=[A-Z])(.*?)(?= \d{1,2}\. [A-Z]|Respectfully)", T):
        words = []
        for c in re.finditer(r"(?<!\) )\b(Batten|Richards|Ellison|Lyons|Meadows) Dep\w*\.? ?((?:\d+:\d+(?:-(?:\d+:)?\d+)?(?:, )?)+)", m[2]):
            for p, a, q, b in re.findall(r"(\d+):(\d+)(?:-(?:(\d+):)?(\d+))?", c[2]):
                p, a, q, b = int(p), int(a), int(q or p), int(b or a)
                for n in range(p, q + 1): words.append(" ".join(D[c[1]].get(n, [])[(a - 1 if n == p else 0):(b if n == q else 25)]))
        if words: out.append({"n": int(m[1]), "fact": m[2], "cited": words})
    return out


grams = lambda t: (lambda w: {tuple(w[i:i + 3]) for i in range(len(w) - 2)})(tok(t))


if __name__ == "__main__":   # budget = share of the record's words that the large model must read; a fact counts if 1 unit that it cites is inside
    U = json.load(open(sys.argv[1], encoding="utf-8")); folder = pathlib.Path(sys.argv[2]); F = facts(folder); G = [grams(u["text"]) for u in U]; W = [len(u["text"].split()) for u in U]; cuts = (.05, .1, .15, .3)
    for f in F: c = set().union(*map(grams, f["cited"])); f["hit"] = [i for i, g in enumerate(G) if len(g) >= 4 and (len(g & c) >= .5 * len(g) or len(g & c) >= .6 * len(c))]
    F = [f for f in F if f["hit"]]; print(len(F), "facts of the other side found in", len(U), "units")

    def recall(v):
        at, n = {}, 0
        for i in sorted(range(len(U)), key=lambda i: -v[i]): n += W[i]; at[i] = n / sum(W)
        return [100 * sum(min(at[i] for i in f["hit"]) <= k for f in F) / len(F) for k in cuts]
    B = [p["text"] for b in ("31-0", "30-0") for p in storm.passages(next(folder.glob(b + "*")))]; R = random.Random(0); rnd = [recall([R.random() for _ in U]) for _ in range(100)]
    for name, r in {"matters to the dispute (new)": recall([-u["danger"]["left_out_neutral"] for u in U]), "left out and harmful (old question)": recall([u["danger"]["left_out_harmful"] for u in U]), "helps the other side": recall([u["helps"]["other"] for u in U]),
                    "shared words, no model": recall(jev_scan.word_check(U, B)), "chance": [sum(c) / len(c) for c in zip(*rnd)]}.items(): print(f"{name:36}", {f"top {round(k * 100)}%": f"{x:.0f}%" for k, x in zip(cuts, r)})
