"""Does the check see that a fact is missing? Real filings, certain labels, nothing written by hand.
Each numbered fact in a filed statement of facts cites pages and lines of testimony. Show the check that testimony, first with the
whole statement, then with only that 1 fact deleted. Right = "in the text" the first time and "missing" the second time.
usage: python missing_test.py TEXT_FOLDER ENV_FILE"""
import json, pathlib, re, sys
import cited_test as C, graph, jev_scan

NAME = {"Plaintiff": "Batten", "Lyon": "Lyons"}


def clean(p): return " ".join(re.sub(r"Case \d:.*?Page \d+ of \d+(?:\s+\d+)?", " ", open(p, encoding="utf-8").read(), flags=re.S).split())


def food_city(folder):
    T = clean(next(folder.glob("30-0*"))); T = T[T.index("1. Plaintiff, Christopher"):]; D = {k: C.pages(folder / (v + ".txt")) for k, v in C.DEPO.items()}; out, at, n = [], 0, 1
    while m := re.compile(rf"(?:^| ){n}\. (?=[A-Z])").search(T, at):   # numbers must follow each other
        e = re.compile(rf" {n + 1}\. (?=[A-Z])").search(T, m.end()); body = T[m.end():e.start() if e else m.end() + 600]; words = []; who = None
        for c in re.finditer(r"(Plaintiff|Batten|Richards|Ellison|Lyon|Meadows)[’'s]* [Dd]epo?\w*\.?|p\.? ?(\d+),? ?lines?\.?,? ?(\d+)(?: ?[-–] ?(\d+)| to p\. ?(\d+),? ?line ?(\d+))?", body):
            if c[1]: who = NAME.get(c[1], c[1]); continue
            if not who: continue
            p, a, q, b = int(c[2]), int(c[3]), int(c[5] or c[2]), int(c[6] or c[4] or c[3])
            for k in range(p, q + 1): words.append(" ".join(D[who].get(k, [])[(a - 1 if k == p else 0):(b if k == q else 25)]))
        out.append({"n": n, "fact": re.sub(r"\((?:Ex|Es)\..*?\)\.?", "", body).strip(), "cited": [w for w in words if w]}); at = m.end(); n += 1
    return out


def plaintiff(folder):
    T = clean(next(folder.glob("44-0*"))); T = T[T.index("1. Matthew Batten"):]; F = {f["n"]: f["cited"] for f in C.facts(folder)}
    return [{"n": int(m[1]), "fact": re.sub(r"\(?\b(?:Batten|Richards|Ellison|Lyons|Meadows) Dep.*$", "", m[2]).strip(), "cited": F.get(int(m[1]), [])} for m in re.finditer(r"(?:^| )(\d{1,2})\. (?=[A-Z])(.*?)(?= \d{1,2}\. [A-Z]|Respectfully)", T)]


def auc(a, b): return sum((x > y) + (x == y) / 2 for x in a for y in b) / len(a) / len(b)


if __name__ == "__main__":
    folder, key, spent = pathlib.Path(sys.argv[1]), graph.load_key(sys.argv[2]), [0, None]; R = []
    for side, F in (("Food City", food_city(folder)), ("Mr. Batten", plaintiff(folder))):
        whole = "\n".join(f["fact"] for f in F); T = [dict(f, ex=" ".join(" ".join(f["cited"]).split()[:250])) for f in F]; T = [f for f in T if len(f["ex"].split()) >= 12]
        Q = lambda f: f'How does the brief deal with this fact from the exhibits? Exhibit: "{f["ex"]}"'
        full = graph.ask(key, whole, [Q(f) for f in T], graph.TREAT, spent)
        for f, p in zip(T, full):
            rest = [g["fact"] for g in F if g["n"] != f["n"]]; d = graph.ask(key, "\n".join(rest), [Q(f)], graph.TREAT, spent)[0]
            w = [1 - jev_scan.word_check([{"text": f["ex"]}], X)[0] for X in (rest + [f["fact"]], rest)]
            R.append({"side": side, "n": f["n"], "there": p["absent"], "gone": d["absent"], "w_there": w[0], "w_gone": w[1], "fact": f["fact"][:110]})
        print(side, len(F), "facts,", len(T), "with testimony", flush=True)
    for name, X in (("all", R), ("Food City", [r for r in R if r["side"] == "Food City"]), ("Mr. Batten", [r for r in R if r["side"] != "Food City"])):
        n = len(X); a, b = [r["there"] for r in X], [r["gone"] for r in X]; wa, wb = [r["w_there"] for r in X], [r["w_gone"] for r in X]; cut = max(set(wa + wb), key=lambda c: sum(x < c for x in wa) + sum(x >= c for x in wb))
        print(f"{name}: n={n} | Jev: missing seen {sum(x >= .5 for x in b)}/{n}, present seen {sum(x < .5 for x in a)}/{n}, goes up {sum(y > x for x, y in zip(a, b))}/{n}, AUC {auc(b, a):.3f} | words at its best limit: missing {sum(x >= cut for x in wb)}/{n}, present {sum(x < cut for x in wa)}/{n}, AUC {auc(wb, wa):.3f}")
    json.dump(R, open(graph.HERE / "data" / "missing_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in R:
        if r["there"] >= .5 or r["gone"] < .5: print(r["side"], r["n"], round(r["there"], 2), round(r["gone"], 2), r["fact"])
    print(f"${spent[0] * jev_scan.PRICE:.4f}")
