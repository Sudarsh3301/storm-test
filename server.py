"""Local page + live check.  usage: python server.py MATTER.json ENV_FILE  -> http://127.0.0.1:8717
The key stays in this process. Each check asks Jev again about every gap, with your new text (about $0.0001)."""
import functools, http.server, json, pathlib, shutil, sys, tempfile
import graph, jev_scan

KEY = graph.load_key(sys.argv[2]); SPENT = [0, None]
FILE = graph.HERE / "web" / (pathlib.Path(sys.argv[1]).stem + ".graph.json")


def board(W, out, texts):
    """Puts the closed replies on a throwaway copy of the Irys blackboard, so the real board stays as the run left it and a demo can be repeated.
    Every attack, proof or not, stays open until a reply closes it."""
    from board import Board
    G = W["attacks"]; by = {}   # gap id -> the text that closed it (the answers are cached: no new cost)
    for t in texts:
        for i, s in graph.recheck(KEY, G, [t], SPENT)["state"].items():
            if s == "closed": by.setdefault(i, t)
    new = {i: by.get(i, "The brief already gives a reason why this fact does not hurt.") for i, s in out["state"].items() if s == "closed"}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        shutil.copytree(graph.HERE / ".blackboard", pathlib.Path(tmp) / ".blackboard")
        b = Board.open(W["board"]["id"], pathlib.Path(tmp))
        try:
            for i, t in new.items(): b.answer(i, t)
            for p in W["pillars"]:
                X = [g["id"] for g in G if g["proof"] and p["id"] in g["at"]]
                if X and all(i in new for i in X): b.repair(p["id"], "\n\n".join(dict.fromkeys(new[i] for i in X)))
            r = b.ready()
            failed = [f"The attack on argument {p} failed" for p, a in W.get("run", {}).get("agents", {}).items() if a["status"] == "failed"]   # as in attack.py
            if failed: r.update(ready=False, blockers=r["blockers"] + failed)
            return r
        finally: b.close()


class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        if self.path.split("?")[0].endswith(".graph.json"): self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if self.path != "/check" or self.headers.get("Content-Type") != "application/json" or not 0 < n < 20000: return self.send_error(400)   # JSON only: another website cannot spend your money
        try:
            texts = [str(t) for t in json.loads(self.rfile.read(n))["texts"]]
            texts = [t for t in texts if t.strip()][:20]
            W = json.load(open(FILE, encoding="utf-8"))   # read at each check: a finished run needs no restart
            out = graph.recheck(KEY, W["attacks"], texts, SPENT)
            if "board" in W:
                try: out["board"] = board(W, out, texts)
                except (SystemExit, Exception) as e: print("no blackboard:", type(e).__name__, e, file=sys.stderr)   # the live check still works
            out["spent"] = round(SPENT[0] * jev_scan.PRICE, 5)
        except (SystemExit, Exception) as e: return self.send_error(502, type(e).__name__)
        b = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


print("http://127.0.0.1:8717/try.html?m=" + pathlib.Path(sys.argv[1]).stem, flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", 8717), functools.partial(H, directory=str(graph.HERE / "web"))).serve_forever()
