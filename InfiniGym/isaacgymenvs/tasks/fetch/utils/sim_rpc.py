"""File-based local RPC shared by the FetchBench sim (client) and the VORM
inference server that lives in the separate `vorm` conda env (server).

Pure Python (no torch / isaacgym) so BOTH envs can import it. Protocol is the
single-in-flight request/response layout used by the earlier closed-loop work
(VLM_SIM_RPC_SPEC.md, commit cac7da2):

    <root>/req/<id>.json  (+ <id>.ready)   written by the client
    <root>/resp/<id>.json (+ <id>.ready)   written by the server
    <root>/payload/*                        binaries (npz) referenced by relative path

Rules: JSON is published atomically (tmp + os.replace); `.ready` is the only
barrier (producer writes payload -> json -> ready; consumer waits on ready).

A client started with `fresh=False` resumes the id counter from the files
already present, so several sim processes can talk to ONE long-lived server
one after another (ids stay monotonic as the server expects).
"""
import glob
import json
import os
import shutil
import time
import traceback

PROTOCOL_VERSION = 1
POLL_SEC = 0.02
RESP_TIMEOUT = 600.0


class RpcError(RuntimeError):
    def __init__(self, message, tb=None):
        super().__init__(message)
        self.remote_traceback = tb


def _atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _touch(path):
    with open(path, "w") as f:
        f.flush()
        os.fsync(f.fileno())


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _wait_for(path, timeout, poll):
    t0 = time.time()
    while not os.path.exists(path):
        if timeout is not None and (time.time() - t0) > timeout:
            raise TimeoutError("timed out waiting for %s" % path)
        time.sleep(poll)
    return True


class _Layout(object):
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.req = os.path.join(self.root, "req")
        self.resp = os.path.join(self.root, "resp")
        self.payload = os.path.join(self.root, "payload")

    def ensure(self):
        for d in (self.req, self.resp, self.payload):
            os.makedirs(d, exist_ok=True)

    def req_json(self, i):
        return os.path.join(self.req, "%d.json" % i)

    def req_ready(self, i):
        return os.path.join(self.req, "%d.ready" % i)

    def resp_json(self, i):
        return os.path.join(self.resp, "%d.json" % i)

    def resp_ready(self, i):
        return os.path.join(self.resp, "%d.ready" % i)

    def payload_path(self, name):
        return os.path.join(self.payload, name)

    def rel(self, abs_path):
        return os.path.relpath(abs_path, self.root).replace(os.sep, "/")

    def abs(self, rel_path):
        return os.path.join(self.root, rel_path)

    def max_req_id(self):
        ids = []
        for p in glob.glob(os.path.join(self.req, "*.json")):
            try:
                ids.append(int(os.path.splitext(os.path.basename(p))[0]))
            except ValueError:
                pass
        return max(ids) if ids else -1


class RpcClient(object):
    """`call(method, **kw)` -> response dict (without the ok/v/id envelope
    stripped; `ok` is checked and a RpcError raised on failure)."""

    def __init__(self, root, resp_timeout=RESP_TIMEOUT, poll=POLL_SEC, fresh=False):
        self.io = _Layout(root)
        if fresh and os.path.isdir(self.io.root):
            shutil.rmtree(self.io.root)
        self.io.ensure()
        self._id = 0 if fresh else self.io.max_req_id() + 1
        self.resp_timeout = resp_timeout
        self.poll = poll

    def payload_path(self, name):
        return self.io.payload_path(name)

    def rel(self, abs_path):
        return self.io.rel(abs_path)

    def abs(self, rel_path):
        return self.io.abs(rel_path)

    def call(self, method, timeout=None, **kwargs):
        i = self._id
        body = {"v": PROTOCOL_VERSION, "id": i, "method": method}
        body.update(kwargs)
        _atomic_write_json(self.io.req_json(i), body)
        _touch(self.io.req_ready(i))
        _wait_for(self.io.resp_ready(i),
                  self.resp_timeout if timeout is None else timeout, self.poll)
        resp = _read_json(self.io.resp_json(i))
        self._id += 1
        if not resp.get("ok", False):
            raise RpcError(resp.get("error", "unknown server error"),
                           resp.get("traceback"))
        return resp


class RpcServer(object):
    """Serves `handler(method, req) -> dict` until a `close` request."""

    def __init__(self, root, handler, poll=POLL_SEC, fresh=True):
        self.io = _Layout(root)
        if fresh and os.path.isdir(self.io.root):
            shutil.rmtree(self.io.root)
        self.io.ensure()
        self.handler = handler
        self.poll = poll

    def payload_path(self, name):
        return self.io.payload_path(name)

    def rel(self, abs_path):
        return self.io.rel(abs_path)

    def abs(self, rel_path):
        return self.io.abs(rel_path)

    def serve_forever(self, ready_file=None):
        if ready_file:
            _touch(ready_file)
        next_id = 0
        while True:
            _wait_for(self.io.req_ready(next_id), timeout=None, poll=self.poll)
            req = _read_json(self.io.req_json(next_id))
            method = req.get("method", "")
            try:
                body = self.handler(method, req) or {}
                resp = {"v": PROTOCOL_VERSION, "id": next_id, "ok": True}
                resp.update(body)
            except Exception as exc:  # noqa: BLE001 - reported to the client
                resp = {"v": PROTOCOL_VERSION, "id": next_id, "ok": False,
                        "error": "%s: %s" % (type(exc).__name__, exc),
                        "traceback": traceback.format_exc()}
            _atomic_write_json(self.io.resp_json(next_id), resp)
            _touch(self.io.resp_ready(next_id))
            if method == "close":
                break
            next_id += 1
