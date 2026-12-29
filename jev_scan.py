"""Ask Jev about every exhibit statement, with the whole brief as the shared text. Compares with the free word check.
usage: python jev_scan.py ENV_FILE OUT.json BRIEF.txt[+MORE.txt] RECORD.txt [RECORD.txt ...]   needs TYPESAFE_API_KEY (or jev) in ENV_FILE (never printed)
       ENV_FILE = --words : word check only, no network;  --cost : only count statements and dollars"""
import collections, hashlib, json, math, pathlib, re, sys, time, urllib.error, urllib.request
import storm

D = pathlib.Path(__file__).parent / "data"; SIZE, PRICE, STOP = 130, 0.042e-6, 0.04   # dollars for 1 input token; the run stops before this total
DANGER = {"stated": "It says this", "left_out_harmful": "Left out, and the other side could use it", "left_out_neutral": "Left out, and it does not matter"}
ASK = {"danger": ("How does the brief treat this exhibit text?", DANGER)}


def sentences(t, cap=60):
    """Whole text, nothing dropped: a sentence over 60 words is split into parts, at ; or , where possible."""
    out = []
    for s in re.split(r"(?<=[a-z0-9)\"”][.?!])[\"”]?\s+(?=[A-Z\"“(])", t):
        w = s.split()
        while len(w) > cap:
            k = next((i for i in range(cap, cap // 2, -1) if w[i - 1][-1] in ";,:"), cap); out.append(" ".join(w[:k])); w = w[k:]
        out.append(" ".join(w))
    return out


def statements(files):
    out, seen = [], set()
    for f in files:
        for p in storm.passages(f):
            for s in sentences(p["text"]):
                k = re.sub(r"\W", "", s.lower())
                if len(s.split()) >= 8 and k not in seen: seen.add(k); out.append({"file": p["file"], "line": p["line"], "text": s})
    return out


def word_check(S, B):
    """RINSE's content reader without its reranker: the best passage for each 4-word piece, rare words count more."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW
    tok = lambda t: [re.sub(r"(ing|ed|es|s|ation|ment)$", "", w) for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in SW]
    docs = [set(tok(t)) for t in B + [s["text"] for s in S]]; df = collections.Counter(w for d in docs for w in d); idf = lambda w: math.log((len(docs) + 1) / (df[w] + 1)) + 1
    BS, out = docs[:len(B)], []
    for s in S:
        W = tok(s["text"]); G = [W[i:i + 4] for i in range(0, max(1, len(W) - 3), 2)]
        out.append(sum(max(sum(idf(w) for w in g if w in b) / sum(idf(w) for w in g) for b in BS) for g in G) / len(G) if W else 1.0)
    return out


def ask(key, brief, S, kind, spent, cache=D / "jev_cache.jsonl"):
    """Every answer is saved as soon as it arrives, so a stopped run continues without paying twice."""
    q, options = ASK[kind]; name = lambda s: hashlib.md5(json.dumps([brief, q, options, s["text"]]).encode()).hexdigest()
    have = {k: v for k, v in map(json.loads, open(cache, encoding="utf-8"))} if cache.exists() else {}
    todo = [s for s in S if name(s) not in have]
    if todo:
        for a in range(0, len(todo), SIZE):
            part = todo[a:a + SIZE]; new = send(key, brief, part, q, options, spent)
            with open(cache, "a", encoding="utf-8") as f: f.writelines(json.dumps([name(s), p]) + "\n" for s, p in zip(part, new))
            have.update((name(s), p) for s, p in zip(part, new))
    return [have[name(s)] for s in S]


def send(key, brief, S, q, options, spent):
    out = []
    for a in range(0, len(S), SIZE):
        if spent[0] * PRICE > STOP: raise SystemExit(f"stopped at ${spent[0] * PRICE:.3f}")
        Q = {f"q{i}": {"type": "choice", "instructions": f"{q} {s['text']}", "criteria": options} for i, s in enumerate(S[a:a + SIZE])}
        req = urllib.request.Request("https://api.typesafe.ai/v1/systemone", json.dumps({"model": "jev-latest", "state": brief, "questions": Q}).encode(), {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "storm-test"})
        for go in (0, 1, 2):
            try: r = json.loads(urllib.request.urlopen(req, timeout=90).read()); break
            except urllib.error.HTTPError as e:
                if e.code == 400 and b"max_tokens" in (m := e.read()): r = None; break
                if go == 2 or e.code not in (429, 500, 502, 503, 529): raise SystemExit(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
                time.sleep(4)
        if r is None:
            part = S[a:a + SIZE]; h = len(part) // 2; out += send(key, brief, part[:h], q, options, spent) + send(key, brief, part[h:], q, options, spent); continue
        spent[0] += r.get("usage", {}).get("input_tokens", 0); spent[1] = r.get("model")
        out += [r["answers"][f"q{i}"]["probabilities"] for i in range(len(Q))]
    return out


if __name__ == "__main__":
    mode, out, brief, files = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3].split("+"), sys.argv[4:]
    S = statements(files); B = [p["text"] for b in brief for p in storm.passages(b)]; text = "\n".join(B); words = sum(len(s["text"].split()) for s in S)
    if mode == "--cost":
        n = -(-len(S) // SIZE); print(len(files), "files |", len(S), "statements |", words, "words | brief", len(text.split()), "words |", n, "requests | about $", round((n * len(text.split()) * 1.5 + words * 1.45 + len(S) * 90 + 0.14 * 1e5 * 0) * PRICE, 3)); raise SystemExit
    for s, c in zip(S, word_check(S, B) if mode == "--words" else [None] * len(S)): s["words"] = c
    if mode != "--words":
        STOP = float(__import__("os").environ.get("STOP", STOP))
        key = next(l.split("=", 1)[1].strip().strip("\"'") for l in open(mode, encoding="utf-8") if re.match(r"\s*(export\s+)?(TYPESAFE_API_KEY|jev)\s*=", l))
        spent, t = [0, None], time.time()
        for s, p in zip(S, ask(key, text, S, "danger", spent)): s["danger"] = p
        S.sort(key=lambda s: -s["danger"]["left_out_harmful"]); print(f"{spent[1]}: {spent[0]} input tokens = ${spent[0] * PRICE:.4f}, {time.time() - t:.0f} s")
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False); print(len(S), "statements")
