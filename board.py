"""The argument board, kept by the Irys blackboard MCP server (stdio). Self-test: python board.py --test"""
import json, os, queue, shutil, subprocess, sys, tempfile, threading

class Board:
    # ponytail: one server and one writer per board; the server caches state, so two processes would overwrite each other.
    def __init__(self, root, id=None):
        cmd = json.loads(os.environ.get("STORM_BOARD_CMD") or '["npx","--prefer-offline","-y","@iqidis/blackboard-mcp@0.2.4"]')
        cmd[0] = shutil.which(cmd[0]) or cmd[0]  # npx is npx.cmd on Windows
        env = {**os.environ, "BLACKBOARD_MCP_OUTPUT": "json", "CLAUDE_PROJECT_DIR": os.path.abspath(root)}
        self.lock, self.lines, self.n, self.id = threading.RLock(), queue.Queue(), 0, id
        try:
            self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, encoding="utf-8")
            threading.Thread(target=self._read, daemon=True).start()
            self._rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "storm", "version": "1"}})
            self._send(method="notifications/initialized")
        except (OSError, RuntimeError) as e:
            raise RuntimeError(f"blackboard server did not start ({' '.join(cmd)}): {e}") from e

    def _read(self):
        for line in self.p.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _send(self, **msg):
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", **msg}) + "\n")
        self.p.stdin.flush()

    def _rpc(self, method, params):
        with self.lock:
            self.n += 1
            self._send(id=self.n, method=method, params=params)
            while True:
                try:
                    line = self.lines.get(timeout=120)  # long: the first npx run downloads the package
                except queue.Empty:
                    raise RuntimeError("blackboard server did not answer in 120 s")
                if line is None:
                    self.lines.put(None)
                    raise RuntimeError("blackboard server stopped")
                m = json.loads(line) if line.startswith("{") else {}
                if m.get("id") == self.n:
                    if "error" in m:
                        raise RuntimeError(f"blackboard: {m['error']}")
                    return m["result"]

    def _tool(self, name, **args):
        if self.id:
            args["blackboard_id"] = self.id
        r = self._rpc("tools/call", {"name": name, "arguments": args})
        text = r["content"][0]["text"]
        out = {"error": text} if r.get("isError") else json.loads(text)
        if "error" in out:
            raise RuntimeError(f"blackboard {name}: {out['error']}")
        return out

    @classmethod
    def new(cls, task, root):
        b = cls(root)
        b.id = b._tool("bb_create", task=task)["blackboard_id"]
        return b

    @classmethod
    def open(cls, id, root):
        b = cls(root, id)
        b._tool("bb_convergence")  # fails now if there is no such board
        return b

    def _state(self):  # read each time, so open() has nothing to rebuild
        s = self._tool("bb_get_state", entry_status="active,disputed,superseded", max_entries=10**9)
        pillars = {e["tags"][1]: e for e in s["entries"] if e["tags"][0] == "pillar" and e["status"] != "superseded"}
        return s["entries"], s["signals"], pillars  # signals = open questions only

    def _add(self, by, type, content, tags, **more):
        self._tool("bb_add_entries", entries=[dict(type=type, content=content, tags=tags, **more)], worker_id=by)

    def pillar(self, pid, text):
        self._add("brief", "strategy", text, ["pillar", str(pid)])

    def attack(self, g, pids, by):
        with self.lock:
            now = self._state()[2]
            self._add(by, "observation", g["gap"], ["attack", str(g["id"])],
                      source={"document": g["file"], "section": f"page {g['page']}, line {g['line']}", "evidence": g["quote"]},
                      contradicts_entries=[now[str(p)]["id"] for p in pids],
                      opens_questions=[f"Attack {g['id']}: what is the reply?"])  # must differ per attack or the server merges them

    def answer(self, gid, text, by="lawyer"):
        with self.lock:
            entries, signals, _ = self._state()
            mine = {e["id"] for e in entries if e["tags"] == ["attack", str(gid)]}
            if not mine:
                raise KeyError(f"no attack {gid} on the board")
            self._add(by, "analysis", text, ["answer", str(gid)], addresses_signals=[s["id"] for s in signals if s["origin_entry"] in mine])

    def repair(self, pid, text):
        """Replace a disputed pillar. Does nothing (False) while one of its attacks is unanswered."""
        with self.lock:
            entries, signals, now = self._state()
            old, asked = now[str(pid)], {s["origin_entry"] for s in signals}
            ids = {e["id"] for e in entries if e["tags"] == ["pillar", str(pid)]}
            if old["status"] != "disputed" or any(e["id"] in asked and ids & set(e.get("contradicts_entries", [])) for e in entries):
                return False
            self._add("lawyer", "strategy", text, ["pillar", str(pid)], supersedes_entries=[old["id"]])
            return True

    def ready(self):
        c = self._tool("bb_convergence")
        n = c["summary"]["open_signals"]  # the server does not count these (medium priority) as blockers
        blockers = c["blockers"] + ([f"{n} attack(s) unanswered"] if n else [])
        return {"id": self.id, "ready": not blockers, "blockers": blockers, "open": n}

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()

def test():
    with tempfile.TemporaryDirectory() as root:
        g = lambda i: {"id": i, "gap": f"Left-out fact {i} – §", "quote": "q", "file": "a.txt", "page": 1, "line": i}
        b = Board.new("self-test", root)
        b.pillar("P1", "first argument")
        b.pillar("P2", "second argument")
        assert b.ready()["ready"]
        threads = [threading.Thread(target=b.attack, args=(g(i), p, "attacker-A")) for i, p in ((1, ["P1"]), (2, ["P2"]), (3, ["P1", "P2"]))]
        [t.start() for t in threads]
        [t.join() for t in threads]
        r = b.ready()
        assert not r["ready"] and r["open"] == 3 and "2 disputed entry/entries" in r["blockers"], r
        b.answer(1, "reply 1")
        assert b.ready()["open"] == 2
        assert not b.repair("P1", "too early")  # attack 3 still open
        b.close()
        b = Board.open(b.id, root)  # same board, new server
        assert b.ready()["open"] == 2
        b.answer(2, "reply 2")
        b.answer(3, "reply 3")
        r = b.ready()
        assert r["open"] == 0 and not r["ready"], r  # answered but still disputed
        assert b.repair("P1", "first, repaired") and b.repair("P2", "second, repaired")
        assert b.ready() == {"id": b.id, "ready": True, "blockers": [], "open": 0}, b.ready()
        b.attack(g(4), ["P1"], "attacker-B")  # a repaired pillar can be disputed again
        r = b.ready()
        assert r["open"] == 1 and "1 disputed entry/entries" in r["blockers"], r
        b.answer(4, "reply 4")
        assert b.repair("P1", "first, repaired twice") and b.ready()["ready"]
        b.close()
        try:
            Board.open("nope", root)
            raise AssertionError("opened a missing board")
        except RuntimeError as e:
            assert "not found" in str(e), e
    print("board.py: ok")

if __name__ == "__main__" and "--test" in sys.argv:
    test()
