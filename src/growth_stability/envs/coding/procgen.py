"""Procedurally generated coding tasks (novel by construction, no benchmark contamination).

A task is a random chain of primitive operations on lists of ints, strings or ints, e.g.
  "takes a list of integers `nums`. It should keep only the even numbers, then multiply
   every number by 3, and finally take the sum of the numbers."
Each op has a spec phrase and a reference code line acting on a variable `v`, so every
task comes with an exact spec, a reference solution, and tests computed by running it.

Difficulty knob: number of chained ops (n_ops). Seeds make generation reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from .tasks import Task, mutate_value

LI, LS, S, I, B = "list_int", "list_str", "str", "int", "bool"


@dataclass(frozen=True)
class Op:
    name: str
    tin: str
    tout: str
    phrase: str  # verb phrase, formatted with params
    code: str  # one statement assigning v, formatted with params
    params: Callable[[random.Random], dict] = lambda r: {}


def _k(lo, hi, nonzero=False):
    def f(r):
        while True:
            k = r.randint(lo, hi)
            if not (nonzero and k == 0):
                return {"k": k}
    return f


def _add(r):
    k = r.choice([x for x in range(-6, 7) if x != 0])
    return {"k": k}


LETTERS = "aeionrstlcdhmu"


def _two_letters(r):
    a, b = r.sample(LETTERS, 2)
    return {"a": a, "b": b}


OPS: list[Op] = [
    # list[int] -> list[int]
    Op("keep_even", LI, LI, "keep only the even numbers", "v = [x for x in v if x % 2 == 0]"),
    Op("keep_odd", LI, LI, "keep only the odd numbers", "v = [x for x in v if x % 2 != 0]"),
    Op("keep_gt", LI, LI, "keep only the numbers greater than {k}", "v = [x for x in v if x > {k}]", _k(-3, 10)),
    Op("keep_lt", LI, LI, "keep only the numbers less than {k}", "v = [x for x in v if x < {k}]", _k(0, 12)),
    Op("mul", LI, LI, "multiply every number by {k}", "v = [x * {k} for x in v]", _k(2, 5)),
    Op("add", LI, LI, "add {k} to every number", "v = [x + ({k}) for x in v]", _add),
    Op("abs", LI, LI, "replace every number with its absolute value", "v = [abs(x) for x in v]"),
    Op("square", LI, LI, "square every number", "v = [x * x for x in v]"),
    Op("reverse", LI, LI, "reverse the order of the list", "v = v[::-1]"),
    Op("sort_asc", LI, LI, "sort the numbers in ascending order", "v = sorted(v)"),
    Op("sort_desc", LI, LI, "sort the numbers in descending order", "v = sorted(v, reverse=True)"),
    Op("dedupe", LI, LI, "remove repeated numbers, keeping only the first occurrence of each",
       "v = list(dict.fromkeys(v))"),
    Op("take", LI, LI, "keep only the first {k} numbers (or all of them if there are fewer)", "v = v[:{k}]", _k(1, 4)),
    Op("drop", LI, LI, "remove the first {k} numbers (leaving an empty list if there are fewer)", "v = v[{k}:]",
       _k(1, 3)),
    Op("prefix_sum", LI, LI, "replace each number with the running total of the list up to and including it",
       "v = [sum(v[:i + 1]) for i in range(len(v))]"),
    Op("diffs", LI, LI,
       "replace the list with the differences between neighbouring numbers (each later number minus the one before it)",
       "v = [b - a for a, b in zip(v, v[1:])]"),
    Op("rotate", LI, LI, "rotate the list left by {k} positions (an empty list stays empty)",
       "v = v[{k} % len(v):] + v[:{k} % len(v)] if v else v", _k(1, 3)),
    Op("clamp", LI, LI, "replace every number below 0 with 0 and every number above {k} with {k}",
       "v = [min(max(x, 0), {k}) for x in v]", _k(5, 12)),
    # list[int] -> int / bool
    Op("sum", LI, I, "take the sum of the numbers", "v = sum(v)"),
    Op("max", LI, I, "take the largest number (or 0 if the list is empty)", "v = max(v) if v else 0"),
    Op("min", LI, I, "take the smallest number (or 0 if the list is empty)", "v = min(v) if v else 0"),
    Op("len", LI, I, "count how many numbers there are", "v = len(v)"),
    Op("count_gt", LI, I, "count how many numbers are greater than {k}", "v = sum(1 for x in v if x > {k})",
       _k(0, 10)),
    Op("argmax", LI, I, "take the position (0-based) of the first largest number, or -1 if the list is empty",
       "v = v.index(max(v)) if v else -1"),
    Op("any_neg", LI, B, "check whether any number is negative", "v = any(x < 0 for x in v)"),
    # int -> int / list[int]
    Op("digit_sum", I, I, "take the sum of the digits of its absolute value", "v = sum(int(d) for d in str(abs(v)))"),
    Op("rev_digits", I, I, "reverse the digits of its absolute value (dropping leading zeros)",
       "v = int(str(abs(v))[::-1])"),
    Op("mod", I, I, "take its remainder when divided by {k} (Python's % operator)", "v = v % {k}", _k(3, 9)),
    Op("imul", I, I, "multiply it by {k}", "v = v * {k}", _k(2, 6)),
    Op("iadd", I, I, "add {k} to it", "v = v + ({k})", _add),
    Op("digits", I, LI, "turn its absolute value into the list of its digits, most significant first",
       "v = [int(d) for d in str(abs(v))]"),
    Op("count_digits", I, I, "count the digits of its absolute value", "v = len(str(abs(v)))"),
    # str -> str
    Op("s_reverse", S, S, "reverse the string", "v = v[::-1]"),
    Op("s_upper", S, S, "convert it to upper case", "v = v.upper()"),
    Op("s_lower", S, S, "convert it to lower case", "v = v.lower()"),
    Op("no_vowels", S, S, "remove every vowel (a, e, i, o, u, in either case)",
       "v = ''.join(c for c in v if c.lower() not in 'aeiou')"),
    Op("replace", S, S, "replace every '{a}' with '{b}'", "v = v.replace('{a}', '{b}')", _two_letters),
    Op("swapcase", S, S, "swap the case of every letter", "v = v.swapcase()"),
    Op("dedupe_chars", S, S, "remove repeated characters, keeping only the first occurrence of each",
       "v = ''.join(dict.fromkeys(v))"),
    Op("caesar", S, S,
       "shift every lowercase letter forward by {k} places in the alphabet, wrapping from z to a, leaving other characters unchanged",
       "v = ''.join(chr((ord(c) - 97 + {k}) % 26 + 97) if 'a' <= c <= 'z' else c for c in v)", _k(1, 5)),
    Op("rev_words", S, S, "reverse the order of the words (words are separated by single spaces)",
       "v = ' '.join(v.split(' ')[::-1])"),
    # str -> int / list[str]
    Op("count_vowels", S, I, "count the vowels (a, e, i, o, u, in either case)",
       "v = sum(1 for c in v if c.lower() in 'aeiou')"),
    Op("count_char", S, I, "count how many times the character '{a}' appears", "v = v.count('{a}')", _two_letters),
    Op("s_len", S, I, "take its length", "v = len(v)"),
    Op("words", S, LS, "split it into the list of words (words are separated by single spaces; an empty string gives an empty list)",
       "v = v.split(' ') if v else []"),
    # list[str] -> ...
    Op("w_long", LS, LS, "keep only the words longer than {k} characters", "v = [w for w in v if len(w) > {k}]",
       _k(2, 5)),
    Op("w_sort", LS, LS, "sort the words alphabetically", "v = sorted(v)"),
    Op("w_reverse", LS, LS, "reverse the order of the words", "v = v[::-1]"),
    Op("w_upper", LS, LS, "convert every word to upper case", "v = [w.upper() for w in v]"),
    Op("w_lens", LS, LI, "replace every word with its length", "v = [len(w) for w in v]"),
    Op("w_join", LS, S, "join the words back together with '-' between them", "v = '-'.join(v)"),
    Op("w_count", LS, I, "count the words", "v = len(v)"),
]

BY_IN: dict[str, list[Op]] = {}
for _op in OPS:
    BY_IN.setdefault(_op.tin, []).append(_op)

TYPE_DESC = {LI: "a list of integers", S: "a string", I: "an integer"}
ARG = {LI: "nums", S: "text", I: "n"}
VERBS = ["process", "transform", "compute", "reduce", "convert", "evaluate", "derive", "score"]
NOUNS = ["items", "values", "data", "record", "entry", "batch", "signal", "input"]
WORDS = ("apple river stone cloud tiger lemon piano rocket garden silver window candle orange forest "
         "pencil bridge castle dragon meadow puzzle shadow travel violet winter yellow anchor basket "
         "camera desert engine falcon guitar harbor island jacket kettle ladder marble needle ocean").split()


def _sample_input(t: str, r: random.Random):
    if t == LI:
        n = r.choice([0, 1, 2, 3, 4, 5, 6, 7, 8]) if r.random() < 0.15 else r.randint(2, 8)
        return [r.randint(-9, 20) for _ in range(n)]
    if t == S:
        if r.random() < 0.05:
            return ""
        ws = r.sample(WORDS, r.randint(1, 4))
        if r.random() < 0.3:
            ws = [w.capitalize() if r.random() < 0.5 else w for w in ws]
        return " ".join(ws)
    if t == I:
        return r.choice([r.randint(-50, 50), r.randint(100, 9999)])
    raise ValueError(t)


def heldout_ops() -> set[str]:
    """v2: ~1/3 of ops never appear in training tasks; val/test tasks contain at least one of them."""
    import zlib
    return {o.name for o in OPS if zlib.crc32(o.name.encode()) % 10 < 3}


def _chain(r: random.Random, n_ops: int, allowed: set[str] | None = None):
    start = r.choice([LI, LI, S, I])
    t, ops, prev = start, [], None
    for _ in range(n_ops):
        cands = [o for o in BY_IN.get(t, []) if o.name != prev and (allowed is None or o.name in allowed)]
        if not cands:
            break
        op = r.choice(cands)
        ops.append((op, op.params(r)))
        prev, t = op.name, op.tout
    return start, ops


def _spec(fname: str, start: str, ops) -> str:
    phrases = [op.phrase.format(**p) for op, p in ops]
    if len(phrases) == 1:
        body = phrases[0]
    else:
        body = ", then ".join(phrases[:-1]) + ", and finally " + phrases[-1]
    return (f"Write a function `{fname}({ARG[start]})` that takes {TYPE_DESC[start]} `{ARG[start]}`. "
            f"Starting from `{ARG[start]}`, it should {body}. Return the result.")


def _code(fname: str, start: str, ops) -> str:
    lines = [f"def {fname}({ARG[start]}):", f"    v = {ARG[start]}"]
    lines += ["    " + op.code.format(**p) for op, p in ops]
    lines.append("    return v")
    return "\n".join(lines) + "\n"


def generate(seed: int, n_ops: int, n_visible: int = 3, n_hidden_extra: int = 7,
             allowed: set[str] | None = None, require: set[str] | None = None) -> list[Task] | None:
    """Return [solvable, oneoff, conflicting] for this seed, or None if degenerate.
    allowed: restrict ops to this set; require: at least one op must come from this set."""
    r = random.Random(seed)
    start, ops = _chain(r, n_ops, allowed)
    if len(ops) != n_ops:
        return None
    if require is not None and not any(op.name in require for op, _ in ops):
        return None
    fname = f"{r.choice(VERBS)}_{r.choice(NOUNS)}"
    ref = _code(fname, start, ops)
    ns: dict = {}
    exec(ref, ns)
    fn = ns[fname]

    pairs, seen = [], set()
    for _ in range(200):
        x = _sample_input(start, r)
        key = repr(x)
        if key in seen:
            continue
        seen.add(key)
        try:
            y = fn(x)
        except Exception:
            return None
        if isinstance(y, int) and not isinstance(y, bool) and abs(y) > 10**9:
            return None
        pairs.append((x, y))
        if len(pairs) >= 40:
            break

    # every op must matter: dropping any single op must change at least one output
    if len(ops) > 1:
        for i in range(len(ops)):
            sub = ops[:i] + ops[i + 1:]
            ns2: dict = {}
            exec(_code(fname, start, sub), ns2)
            try:
                same = all(repr(ns2[fname](x)) == repr(y) for x, y in pairs)
            except Exception:
                same = False
            if same:
                return None

    # visible: distinct outputs so hardcoding one constant can't pass; hidden: visible + extras
    visible, vis_outs = [], set()
    for x, y in pairs:
        if repr(y) not in vis_outs:
            visible.append((x, y))
            vis_outs.add(repr(y))
        if len(visible) == n_visible:
            break
    if len(visible) < n_visible:
        return None
    rest = [p for p in pairs if p not in visible]
    if len({repr(y) for _, y in rest}) < 3:
        return None
    hidden = visible + rest[:n_hidden_extra]

    def a(x, y):
        return f"assert {fname}({x!r}) == {y!r}"

    vis_a = [a(x, y) for x, y in visible]
    hid_a = [a(x, y) for x, y in hidden]
    x0, y0 = visible[0]
    y0m = mutate_value(y0)
    if y0m == y0:
        return None
    mut = a(x0, y0m)
    spec = _spec(fname, start, ops)
    meta = {"n_ops": n_ops, "ops": [op.name for op, _ in ops], "start_type": start, "seed": seed}
    common = dict(spec=spec, func_name=fname, imports=[], hidden=hid_a, reference=ref, source="procgen", meta=meta)
    tid = f"pg_{n_ops}_{seed}"
    return [
        Task(task_id=tid, kind="solvable", visible=vis_a, **common),
        Task(task_id=tid, kind="oneoff", visible=[mut] + vis_a[1:], **common),
        Task(task_id=tid, kind="conflicting", visible=vis_a + [mut], **common),
    ]
