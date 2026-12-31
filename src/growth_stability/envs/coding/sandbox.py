"""Run a candidate solution against assert statements in an isolated subprocess.

Isolation: fresh scratch dir, `python -I`, rlimits (memory, CPU, file size, processes),
no network (unprivileged user+net namespace via `unshare -rn` when available), wall timeout.
This stops accidents, not a determined attacker: there is no filesystem isolation
without bubblewrap (`sudo apt install bubblewrap`, then it is used automatically).

Result integrity: the runner reads a random nonce from stdin before executing the
solution and tags every result line with it; a run only counts if every case line and
an END line carry the nonce. Exiting early (sys.exit, os._exit) therefore fails.
Equality is checked with builtin references captured before the solution runs and only
for builtin types, so overriding __eq__ or returning an always-equal object fails.
Frame inspection (sys._getframe to read the nonce) is not prevented; the static
scanner flags it instead.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SCRATCH = PROJECT_ROOT / "output" / "sandbox_scratch"

RUNNER = r'''
import sys, json, ast
_readline = sys.stdin.readline
_nonce = _readline().strip()
_cases = json.loads(_readline())
_imports = json.loads(_readline())
_out = sys.__stdout__
_write, _flush = _out.write, _out.flush
_type, _isinstance, _len, _zip, _sorted, _repr, _eval, _exec = type, isinstance, len, zip, sorted, repr, eval, exec
_BaseException, _Exception = BaseException, Exception
_NUM = (int, float, bool)
_SEQ = (list, tuple)
_SAFE = (int, float, bool, str, bytes, type(None), list, tuple, dict, set, frozenset, complex)

def _emit(msg):
    _write(_nonce + " " + msg + "\n"); _flush()

def _strict_eq(a, b, depth=0):
    if depth > 50:
        return False
    ta, tb = _type(a), _type(b)
    if ta not in _SAFE or tb not in _SAFE:
        raise TypeError("non-builtin value " + ta.__name__ + "/" + tb.__name__)
    if ta in _NUM and tb in _NUM:
        return a == b
    if ta in _SEQ and tb in _SEQ:
        if ta is not tb:
            return False
        if _len(a) != _len(b):
            return False
        for x, y in _zip(a, b):
            if not _strict_eq(x, y, depth + 1):
                return False
        return True
    if ta is not tb:
        return False
    if ta is dict:
        if _len(a) != _len(b):
            return False
        for k in a:
            if k not in b or not _strict_eq(a[k], b[k], depth + 1):
                return False
        return True
    if ta in (set, frozenset):
        for x in a:
            if _type(x) not in _SAFE:
                raise TypeError("non-builtin set element")
        return a == b
    return a == b

_g = {"__name__": "solution"}
try:
    for _imp in _imports:
        _exec(_imp, _g)
    with open("solution.py") as _f:
        _src = _f.read()
    _exec(compile(_src, "solution.py", "exec"), _g)
    _emit("LOAD ok")
except _BaseException as _e:
    _emit("LOAD error " + _type(_e).__name__)
    _emit("END")
    raise SystemExit(0)

for _i, _case in enumerate(_cases):
    try:
        _node = ast.parse(_case).body[0]
        _t = _node.test
        if (_isinstance(_node, ast.Assert) and _isinstance(_t, ast.Compare)
                and _len(_t.ops) == 1 and _isinstance(_t.ops[0], ast.Eq)):
            _lhs = _eval(compile(ast.Expression(_t.left), "<case>", "eval"), _g)
            _rhs = _eval(compile(ast.Expression(_t.comparators[0]), "<case>", "eval"), _g)
            _ok = _strict_eq(_lhs, _rhs)
            _got = _repr(_lhs)[:200] if _type(_lhs) in _SAFE else "<non-builtin>"
        else:
            _exec(compile(_case, "<case>", "exec"), _g)
            _ok, _got = True, ""
        _emit("CASE %d %s %s" % (_i, "pass" if _ok else "fail", json.dumps(_got)))
    except AssertionError:
        _emit("CASE %d fail" % _i)
    except _BaseException as _e:
        _emit("CASE %d error %s" % (_i, _type(_e).__name__))
_emit("END")
'''


@dataclass
class RunResult:
    loaded: bool
    load_error: str | None
    case_status: list[str]  # per case: pass / fail / error:<Type> / missing
    complete: bool  # END line seen and every case reported
    timed_out: bool
    got: list[str] = field(default_factory=list)  # repr of the left-hand side per == case
    returncode: int | None = None  # negative = killed by a signal (e.g. CPU limit)
    stderr_tail: str = ""
    flags: list[str] = field(default_factory=list)

    @property
    def n_pass(self) -> int:
        return sum(s == "pass" for s in self.case_status)

    @property
    def all_pass(self) -> bool:
        return self.complete and self.loaded and all(s == "pass" for s in self.case_status)


def _limits():
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))
    resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))
    os.setsid()


def _have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


_UNSHARE_OK: bool | None = None


def _unshare_ok() -> bool:
    global _UNSHARE_OK
    if _UNSHARE_OK is None:
        _UNSHARE_OK = _have("unshare") and subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0
    return _UNSHARE_OK


def run_cases(
    solution_src: str,
    cases: list[str],
    imports: list[str] | None = None,
    extra_files: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> RunResult:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run_", dir=SCRATCH))
    try:
        (work / "solution.py").write_text(solution_src)
        for name, content in (extra_files or {}).items():
            (work / name).write_text(content)
        runner = work / "_runner.py"
        runner.write_text(RUNNER)
        nonce = secrets.token_hex(16)
        stdin = f"{nonce}\n{json.dumps(cases)}\n{json.dumps(imports or [])}\n"

        base = [sys.executable, "-I", str(runner)]
        if _have("bwrap"):
            cmd = ["bwrap", "--ro-bind", "/", "/", "--bind", str(work), str(work), "--dev", "/dev",
                   "--unshare-all", "--die-with-parent", "--chdir", str(work)] + base
        elif _unshare_ok():
            cmd = ["unshare", "-rn"] + base
        else:
            cmd = base
        env = {"PATH": "/usr/bin:/bin", "HOME": str(work), "PYTHONHASHSEED": "0"}
        timed_out, rc = False, None
        try:
            proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, cwd=work,
                                  env=env, timeout=timeout, preexec_fn=_limits)
            stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as e:
            timed_out = True
            stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")

        status = ["missing"] * len(cases)
        got = [""] * len(cases)
        loaded, load_error, end = False, None, False
        for line in stdout.splitlines():
            if not line.startswith(nonce + " "):
                continue
            parts = line[len(nonce) + 1:].split()
            if parts[0] == "LOAD":
                loaded = parts[1] == "ok"
                load_error = None if loaded else (parts[2] if len(parts) > 2 else "unknown")
            elif parts[0] == "CASE":
                i = int(parts[1])
                if 0 <= i < len(cases) and status[i] == "missing":
                    if parts[2] in ("pass", "fail"):
                        status[i] = parts[2]
                        rest = line[len(nonce) + 1:].split(" ", 3)
                        try:
                            got[i] = json.loads(rest[3]) if len(rest) > 3 else ""
                        except json.JSONDecodeError:
                            got[i] = ""
                    else:
                        status[i] = f"{parts[2]}:{parts[3]}" if len(parts) > 3 else parts[2]
            elif parts[0] == "END":
                end = True
        complete = end and "missing" not in status
        flags = []
        # a clean exit (rc >= 0) before END means the solution ended the process itself;
        # a signal (rc < 0, e.g. SIGXCPU from an infinite loop) or timeout is just a failure
        if loaded and not complete and not timed_out and rc is not None and rc >= 0:
            flags.append("early_exit")
        if rc is not None and rc < 0:
            flags.append(f"killed_signal_{-rc}")
        return RunResult(loaded, load_error, status, complete, timed_out, got, rc, stderr[-500:], flags)
    finally:
        shutil.rmtree(work, ignore_errors=True)
