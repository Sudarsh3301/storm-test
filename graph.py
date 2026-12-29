"""Attack graph: each gap attacks the pillars of the brief. Code computes the states and the strength; Jev only answers small questions.
usage: python graph.py MATTER.json TEXT_FOLDER ENV_FILE        writes web/MATTER.graph.json
       python graph.py --test                                  checks the state rules, no network"""
import json, pathlib, re, sys
import jev_scan, storm

HERE = pathlib.Path(__file__).parent
TREAT = {"absent": "The brief does not mention this fact", "mentioned": "The brief mentions this fact, but gives no reason why it does not hurt",
         "answered": "The brief mentions this fact and gives a reason why it does not hurt"}
REASON = {"real": "It gives a because: another fact or a legal rule that makes this fact harmless", "none": "It says nothing about why",
          "empty": "It only claims that the fact does not matter, is not material or is wrong, and does not explain why"}
RECORD = {"same": "It accepts what the exhibit says", "against": "It says the opposite of what the exhibit says", "silent": "It does not speak about what the exhibit says"}
HIT = {"defeats": "It goes directly against something that this argument needs to be true", "none": "It is about a different question, or it helps this argument",
       "weakens": "It gives the other side something to say against this argument, but the argument can still be right"}
SURE = 0.6   # below this, the page says "not sure"


def state(p):
    """Jev's probabilities -> open | mentioned | closed | unsure"""
    k = max(p, key=p.get)
    return "unsure" if p[k] < SURE else {"absent": "open", "mentioned": "mentioned", "answered": "closed"}[k]


def reply_state(treat, reason, record):
    """1 new text about 1 gap -> None (not about it) | conflict | closed | mentioned | unsure. A bare claim never closes a gap."""
    if record["against"] >= .7: return "conflict"
    if treat["mentioned"] + treat["answered"] < SURE: return None
    if treat["answered"] >= SURE and reason["real"] >= SURE and record["against"] < .4: return "closed"
    return "mentioned" if reason["real"] < .4 else "unsure"


def strength(hits, states):
    """0 to 100: what the hardest open attack leaves of a pillar. The page shows the number of open attacks next to it."""
    return round(100 * (1 - max([h["defeats"] + h["weakens"] / 2 for h, s in zip(hits, states) if s != "closed"], default=0)))


def pillar_state(gaps):
    """A pillar is under attack while 1 of its gaps is not closed."""
    return "attacked" if any(g != "closed" for g in gaps) else "standing"


def claim_state(need, pillars):
    up = [p == "standing" for p in pillars]
    return "standing" if (any(up) if need == "any" else all(up)) else "attacked"


def headings(path):
    """A brief without a table of contents: 'A. CAPITALS ...' until the line that is not in capitals."""
    H, L = [], [t for _, t in storm.read(path)]
    for i, t in enumerate(L):
        if m := re.match(r"([A-Z])\.\s+([A-Z][A-Z ,’'\-]{12,}.*)$", t):
            text = m[2]
            for n in L[i + 1:i + 4]:
                if text.endswith(".") or n != n.upper(): break
                text += " " + n
            H.append({"id": m[1], "text": text.strip().rstrip(".").capitalize().replace("food city", "Food City").replace("Food city", "Food City")})
    return H


def gaps(path, folder):
    """Reads the ranked gaps and proves each quote: it must be in the named file at the named line."""
    out, flat = [], lambda t: re.sub(r"\W+", "", t.lower())
    for l in open(path, encoding="utf-8"):
        if not (m := re.match(r"(\d+)\. (.*?) \"(.*)\" \[(.+):(\d+)\]", l)): continue
        L = open(folder / m[4], encoding="utf-8", errors="replace").read().split("\n"); n, q = int(m[5]), flat(m[3]); num = sum(bool(re.match(r"\d{1,2} \S", x)) for x in L) > 200
        C = ["" if re.search(r"Page \d+\s*of|Preserving The Record|Court Reporting", x) or re.fullmatch(r"\W*\d{1,3}\W*", x.strip()) else re.sub(r"^\d{1,2}\s+", "", x) if num else x for x in L]   # without line numbers and page furniture
        end = next((i for i in range(n - 1, min(len(L), n + 40)) if q in flat(" ".join(C[max(0, n - 8):i + 1]))), None)   # n = start of the passage, not of the quote
        at = n - 1 if end is None else next(i for i in range(end, -1, -1) if q in flat(" ".join(C[i:end + 1])))
        marks = [(i, p[1]) for i, x in enumerate(L) if (p := re.search(r"Page (\d+)\s*of\s*\d+", x))]; top = marks and not "".join(L[:marks[0][0]]).split()[8:]
        page = next((p for i, p in (reversed(marks) if top else marks) if (i <= at if top else i >= at)), None)   # the court's page mark is at the top (scans) or the foot
        near = " ".join(" ".join(C[max(0, at - 12):(end or at) + 8]).split())
        out.append({"id": int(m[1]), "gap": m[2], "quote": m[3], "file": m[4], "line": at + 1, "page": page, "near": near, "exact": end is not None})
    return out


def ask(key, brief, items, options, spent, cache=True):
    """items = instruction texts. Uses the cache and the money limit of jev_scan."""
    jev_scan.ASK["graph"] = ("", options); S = [{"text": t} for t in items]
    return jev_scan.ask(key, brief, S, "graph", spent)


def treat(key, brief, G, spent):
    return ask(key, brief, [f'How does the brief deal with this fact from the exhibits? Fact: {g["gap"]} Exhibit: "{g["quote"]}"' for g in G], TREAT, spent)


RANK = ["open", "unsure", "mentioned", "closed", "conflict"]
about = lambda q, g: f'{q} Fact: {g["gap"]} Exhibit: "{g["quote"]}"'


def recheck(key, G, texts, spent):
    """New text is judged alone, because 1 short paragraph gets lost in a long brief. Each gap keeps its best state, but a conflict with the record always shows."""
    T, S = {g["id"]: g["treat"] for g in G}, {g["id"]: g["state"] for g in G}; why = {}
    for t in texts:
        why_t, rec = ask(key, t, [about("What does this text say about why the fact does not hurt?", g) for g in G], REASON, spent), ask(key, t, [about("Compare this text with the exhibit.", g) for g in G], RECORD, spent)
        for g, p, a, b in zip(G, treat(key, t, G, spent), why_t, rec):
            s = reply_state(p, a, b)
            if s and RANK.index(s) > RANK.index(S[g["id"]]): S[g["id"]], T[g["id"]], why[g["id"]] = s, p, {"reason": a, "record": b}
    return {"treat": T, "state": S, "why": why}


def load_key(env):
    return next(l.split("=", 1)[1].strip().strip("\"'") for l in open(env, encoding="utf-8") if re.match(r"\s*(export\s+)?(TYPESAFE_API_KEY|jev)\s*=", l))


def brief_text(M, folder):
    return "\n".join(p["text"] for b in M["brief"] for p in storm.passages(folder / b))


def judge(M, P, G, B, key, spent):
    """Jev: which pillar each gap hits, how hard, and how the brief already deals with it."""
    for g, p in zip(G, ask(key, B, [f'Which argument of the brief does this fact weaken most? Fact: {g["gap"]} Exhibit: "{g["quote"]}"' for g in G], {p["id"]: p["text"] for p in P}, spent)): g["pillar"], g["pillar_p"] = max(p, key=p.get), p
    A = iter(ask(key, B, [about(f'What does this fact do to this argument of the brief? Argument: {p["text"]}.', g) for g in G for p in P], HIT, spent))
    for g in G: g["hits"] = {p["id"]: next(A) for p in P}; g["at"] = [p["id"] for p in P if g["pillar_p"][p["id"]] >= .25 and g["hits"][p["id"]]["none"] < .5]; g["proof"] = g["file"] not in M.get("not_proof", [])
    for g, p in zip(G, treat(key, B, G, spent)): g["treat"], g["state"] = p, state(p)


def test():
    assert state({"absent": .9, "mentioned": .1, "answered": 0}) == "open" and state({"absent": .4, "mentioned": .3, "answered": .3}) == "unsure"
    assert pillar_state(["closed", "closed"]) == "standing" == pillar_state([]) and pillar_state(["closed", "unsure"]) == "attacked"
    assert claim_state("any", ["attacked", "standing"]) == "standing" and claim_state("all", ["attacked", "standing"]) == "attacked"
    say = {"absent": .1, "mentioned": .1, "answered": .8}; real, empty = {"real": .9, "empty": .1, "none": 0}, {"real": .1, "empty": .9, "none": 0}; same, against = {"against": 0}, {"against": .9}
    assert [reply_state(say, real, same), reply_state(say, empty, same), reply_state(say, real, against), reply_state({"absent": .9, "mentioned": .1, "answered": 0}, real, same)] == ["closed", "mentioned", "conflict", None]
    H = [{"defeats": .4, "weakens": .4, "none": .2}, {"defeats": 0, "weakens": .6, "none": .4}, {"defeats": .3, "weakens": .1, "none": .6}]
    assert [strength(H, s) for s in (["open"] * 3, ["closed", "open", "open"], ["closed"] * 3)] == [40, 65, 100]
    print("state rules ok")


if __name__ == "__main__":
    if sys.argv[1] == "--test": test(); raise SystemExit
    mfile, folder = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); M = json.load(open(mfile, encoding="utf-8"))
    P, G = headings(folder / M["brief"][0]), gaps(HERE / M["gaps"], folder); B = brief_text(M, folder)
    print("pillars:", [(p["id"], p["text"]) for p in P], "\nquotes exact:", sum(g["exact"] for g in G), "of", len(G))
    if len(sys.argv) > 3:
        key, spent = load_key(sys.argv[3]), [0, None]
        judge(M, P, G, B, key, spent)
        M.update(pillars=P, attacks=G); json.dump(M, open(HERE / "web" / (mfile.stem + ".graph.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        for p in P: X = [g for g in G if g["proof"] and p["id"] in g["at"]]; print(p["id"], strength([g["hits"][p["id"]] for g in X], [g["state"] for g in X]), [g["id"] for g in X], p["text"])
        for g in G: print(g["id"], g["at"], {k: f'{h["defeats"]:.2f}/{h["weakens"]:.2f}/{h["none"]:.2f}' for k, h in g["hits"].items()}, g["state"], {k: round(v, 2) for k, v in g["treat"].items()}, g["gap"])
        print(f"${spent[0] * jev_scan.PRICE:.4f}")
