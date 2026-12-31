"""Shared code for train.py and eval.py: the settings, answer scoring, the Prolog
runner, the knowledge-base search tool, the prompts, the OpenRouter client and
the search protocol. This is the code behind the Qwen3-4B results in the paper,
split out of one Colab cell; the method is unchanged."""


class C:
    """Every setting of the paper's runs. Change one from the command line with
    --set NAME=VALUE (train.py and eval.py), or edit it here."""

    POLICY_MODEL = "Qwen/Qwen3-4B-Instruct-2507"   # the model that is trained
    TEACHER_MODEL = "anthropic/claude-haiku-5.5"   # OpenRouter ids
    JUDGE_MODEL = "anthropic/claude-haiku-5.5"
    SEED = 0

    # API budget per dataset run, USD (hard caps)
    TEACHER_CAP = 12.0
    JUDGE_CAP = 6.0
    API_CONCURRENCY = 16
    TEACHER_ROUNDS = 5                    # retries until a teacher query binds the gold

    # model
    LORA_R = 32
    LORA_ALPHA = 64
    DTYPE = "bfloat16"
    MAX_MODEL_LEN = 8192
    VLLM_MEM = 0.35                       # GPU share for vLLM while training; eval.py uses EVAL_VLLM_MEM
    EVAL_VLLM_MEM = 0.85
    MAX_NEW_EXTRACT = 1280
    MAX_NEW_QUERY = 512
    MB_TOKENS = 8192                      # padded tokens per micro-batch

    # SFT
    SFT_EPOCHS = 3
    SFT_LR = 1e-4
    SFT_STEP_TOKENS = 32768

    # RL (GRPO, no KL, no clipping)
    RL_LR = 1e-5
    RL_CORPUS_STEPS = 150
    RL_QUERY_STEPS = 120
    CHUNKS_PER_STEP = 16                  # half evidence chunks, half distractors
    QUESTIONS_PER_STEP = 16
    GROUP = 8
    INVALID_PENALTY = 0.5                 # x fraction of output lines that do not parse
    FLAG_PENALTY = 0.5                    # x fraction of facts the judge flags as unsupported
    EMPTY_PENALTY = 0.3                   # an extraction with no valid line
    COVERAGE_BONUS = 0.3                  # x fraction of the chunk's names / numbers in the facts
    HARDCODE_PENALTY = 0.5                # a query that writes a gold answer as a constant
    BAD_PROGRAM_PENALTY = 0.1

    # Prolog (tabling on: Horn rules loop at 10x without it)
    PL_TIMEOUT = 2.0
    PL_MAX_SOL = 64
    PL_POOL = 8

    # search tool
    MAX_KW = 6
    MAX_PRED = 6
    MAX_RULE = 3
    MAX_FACT = 8
    MAX_SEARCHES = 2                      # search rounds before the clause is due

    CKPT_EVERY_S = 1800


def configure(pairs):
    """apply --set NAME=VALUE overrides, keeping each setting's type"""
    for pair in pairs or []:
        name, _, value = pair.partition("=")
        name = name.strip().upper()
        if not hasattr(C, name):
            raise SystemExit(f"unknown setting {name}; see class C in core.py")
        old = getattr(C, name)
        if isinstance(old, bool):
            value = value.lower() in ("1", "true", "yes")
        elif isinstance(old, (int, float)):
            value = type(old)(float(value)) if isinstance(old, int) else float(value)
        setattr(C, name, value)


import collections
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ----------------------------------------------------------------------------- io

_LOG = None


def say(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if _LOG:
        with open(_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def jload(p, default):
    p = Path(p)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return default


def jsave(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, p)


def read_jsonl(p):
    out = []
    if Path(p).exists():
        for line in open(p, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


class Jsonl:
    """Append-only log, flushed to Drive every flush_s seconds."""

    def __init__(self, path, flush_s=30):
        self.path, self.buf, self.last, self.flush_s = Path(path), [], time.time(), flush_s
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, obj):
        with self.lock:
            self.buf.append(json.dumps(obj, ensure_ascii=False))
        if time.time() - self.last > self.flush_s:
            self.flush()

    def flush(self):
        with self.lock:
            if self.buf:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write("\n".join(self.buf) + "\n")
                self.buf = []
            self.last = time.time()


def sha(*xs):
    return hashlib.sha1("\x00".join(map(str, xs)).encode("utf-8")).hexdigest()[:12]


# ----------------------------------------------------------------------------- answers (as 1_build.py)

def norm_arg(s):
    """surface string -> canonical atom, the `canon` rules"""
    if isinstance(s, int):
        return str(s)
    s = str(s).strip()
    if re.fullmatch(r"-?\d+", s):
        return s
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"['’]", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        return "v_empty"
    if not s[0].isalpha():
        s = "v_" + s
    return s[:64]


_ARTICLES = {"a", "an", "the"}
_UNITS = {"m", "km", "ft", "mi", "cm", "mm", "kg", "g", "lb", "lbs", "mph", "kmh", "meters",
          "metres", "feet", "miles", "kilometers", "kilometres", "percent", "usd"}


def norm_answer(s):
    s = unicodedata.normalize("NFKD", str(s)).lower()
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    raw = s.split()
    raw = [t for i, t in enumerate(raw) if not (t in _UNITS and i and raw[i - 1].isdigit())] or raw
    toks = [t for t in raw if t not in _ARTICLES]
    return " ".join(toks or raw)


def set_f1(pred, gold):
    p = {norm_answer(x) for x in pred if str(x).strip()}
    g = {norm_answer(x) for x in gold if str(x).strip()}
    if not g or not p:
        return 0.0
    tp = len(p & g)
    if not tp:
        return 0.0
    pr, rc = tp / len(p), tp / len(g)
    return 2 * pr * rc / (pr + rc)


# ----------------------------------------------------------------------------- Prolog

UNSAFE_WORDS = {
    "assert", "asserta", "assertz", "retract", "retractall", "abolish", "halt", "shell",
    "process_create", "exec", "system", "consult", "load_files", "ensure_loaded", "open",
    "close", "see", "seen", "tell", "told", "read", "read_term", "getenv", "setenv",
    "delete_file", "rename_file", "tmp_file", "setarg", "nb_setval", "b_setval", "nb_getval",
    "flag", "garbage_collect", "with_output_to", "qsave_program", "tab", "put_char",
    "set_prolog_flag", "use_module", "dynamic", "discontiguous", "table", "abolish_all_tables"}
UNSAFE_BARE = {"halt", "seen", "told", "garbage_collect", "abort", "break", "listing", "nl"}
_CALL_RE = re.compile(r"([a-z_][a-zA-Z0-9_]*)\s*\(")
_WORDS_RE = re.compile(r"[a-z_][a-zA-Z0-9_]*")


def body_is_safe(body):
    if ":-" in body:
        return False
    if any(w in UNSAFE_WORDS for w in set(_CALL_RE.findall(body))):
        return False
    return not any(w in UNSAFE_BARE for w in set(_WORDS_RE.findall(_strip_quoted(body))))


def _strip_quoted(s):
    return re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", "''", s)


RUNNER_PL = r"""
:- use_module(library(time)).
:- use_module(library(readutil)).
:- use_module(library(solution_sequences)).
main :- ( getenv('NESY_KB', KB) -> catch(consult(KB), _, true) ; true ), loop.
loop :- read_line_to_string(user_input, L),
        ( L == end_of_file -> true ; handle(L), flush_output, loop ).
handle(L) :-
    (   catch(term_string(Body, L, [variable_names(Vs)]), _, fail)
    ->  ( memberchk('X'=X, Vs) -> run(Body, X) ; writeln('ERR no_X_variable') )
    ;   writeln('ERR syntax') ).
run(Body, X) :-
    catch( ( call_with_time_limit(__TL__, findnsols(__MAX__, X, Body, Xs))
           -> emit(Xs) ; writeln('ERR failed') ),
           E, emit_err(E) ).
emit_err(time_limit_exceeded) :- !, writeln('ERR timeout').
emit_err(E) :- ( catch(term_to_atom(E, A), _, fail) -> true ; A = unknown ),
               format("ERR ~w~n", [A]).
emit(Xs) :- maplist(sol_atom, Xs, As), atomic_list_concat(As, '\t', S), format("OK ~w~n", [S]).
sol_atom(T, A) :- ( atom(T) -> A = T ; number(T) -> atom_number(A, T) ; term_to_atom(T, A) ).
"""


def write_runner(tmp):
    p = Path(tmp) / "runner.pl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(RUNNER_PL.replace("__TL__", str(C.PL_TIMEOUT))
                 .replace("__MAX__", str(C.PL_MAX_SOL)), encoding="utf-8")
    return str(p)


class PrologPool:
    """Persistent swipl processes with one KB consulted once (one per thread)."""

    def __init__(self, kb_path, runner, n=None):
        self.kb, self.runner, self.n = kb_path, runner, n or C.PL_POOL
        self.local, self.lock, self.procs = threading.local(), threading.Lock(), []

    def _proc(self):
        p = getattr(self.local, "p", None)
        if p is not None and p.poll() is None:
            return p
        p = subprocess.Popen(["swipl", "-q", "-s", self.runner, "-g", "main", "-t", "halt"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, bufsize=1,
                             env=dict(os.environ, NESY_KB=self.kb))
        self.local.p = p
        with self.lock:
            self.procs.append(p)
        return p

    def run(self, body):
        """-> (ok, solutions, err)"""
        body = " ".join(str(body).split()).rstrip(".")
        if not body:
            return False, [], "empty"
        if not body_is_safe(body):
            return False, [], "unsafe"
        try:
            p = self._proc()
            p.stdin.write(body + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
        except Exception as e:
            self.local.p = None
            return False, [], f"proc:{type(e).__name__}"
        if not line:
            self.local.p = None
            return False, [], "died"
        line = line.rstrip("\n")
        if line.startswith("OK"):
            return True, [s for s in line[3:].split("\t") if s], ""
        if line.startswith("ERR"):
            return False, [], line[4:] or "error"
        self.local.p = None
        return False, [], "desync"

    def run_many(self, bodies):
        with ThreadPoolExecutor(self.n) as ex:
            return list(ex.map(self.run, bodies))

    def close(self):
        with self.lock:
            for p in self.procs:
                try:
                    p.stdin.close()
                    p.wait(timeout=2)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
            self.procs = []


PROG_RE = re.compile(r"answer\s*\(\s*X\s*\)\s*:-(.*?)\.\s*$", re.S)


def parse_program(text):
    """-> body or None. Takes the last answer(X) :- ... . clause in the text."""
    if not text:
        return None
    t = re.sub(r"```(?:prolog)?", "", text)
    cands = re.findall(r"answer\s*\(\s*X\s*\)\s*:-.*?\.(?=\s*$|\s*\n)", t, re.S)
    if not cands:
        return None
    m = PROG_RE.search(cands[-1].strip())
    body = " ".join(m.group(1).split()) if m else ""
    return body or None


# ----------------------------------------------------------------------------- KB lines

FACT_LINE = re.compile(r"^([a-z][A-Za-z0-9_]*)\((.*)\)\s*\.$")
HEAD_RE = re.compile(r"^([a-z][A-Za-z0-9_]*)\s*(\((.*)\))?$")
PROTECTED = {"member", "append", "length", "atom", "number", "is", "call", "findall", "format",
             "write", "print", "name", "atom_length", "sub_atom", "between", "msort", "sort",
             "nth0", "nth1", "last", "sum_list", "max_list", "min_list", "succ", "plus",
             "true", "fail", "not", "forall", "aggregate_all", "setof", "bagof", "number_codes",
             "atom_number", "atom_string", "split_string", "atomic_list_concat", "string",
             "compound", "var", "nonvar", "ground", "functor", "arg", "copy_term", "answer"}


def balanced(s):
    depth, q = 0, None
    for ch in s:
        if q:
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and q is None


def arity(args):
    depth, n, q = 0, 1, None
    if not args.strip():
        return 0
    for ch in args:
        if q:
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        depth += (ch in "([") - (ch in ")]")
        n += (ch == "," and depth == 0)
    return n


def parse_extraction(text):
    """model output -> {"facts": [...], "rules": [...], "bad": n, "lines": n}.
    One fact or rule per line; anything else is a bad line (and is dropped)."""
    facts, rules, bad, n = [], [], 0, 0
    for raw in (text or "").splitlines():
        line = raw.strip().strip("`").strip()
        if not line or line.startswith("%"):
            continue
        n += 1
        if not line.endswith("."):
            line += "."
        if ":-" in line:
            head, _, body = line[:-1].partition(":-")
            hm = HEAD_RE.match(head.strip())
            if (hm and hm.group(1) not in PROTECTED and balanced(line) and body.strip()
                    and body_is_safe(body)):
                rules.append(f"{head.strip()} :- {body.strip()}.")
            else:
                bad += 1
            continue
        m = FACT_LINE.match(line)
        if m and m.group(1) not in PROTECTED and balanced(m.group(2)) and "(" not in m.group(2):
            facts.append(line)
        else:
            bad += 1
    return {"facts": facts, "rules": rules, "bad": bad, "lines": n}


def pred_of(clause):
    head = clause.split(":-")[0].strip().rstrip(".")
    m = HEAD_RE.match(head)
    if not m:
        return None
    return m.group(1), (arity(m.group(3)) if m.group(2) else 0)


LIBRARY = PROTECTED | {
    "memberchk", "reverse", "predsort", "sumlist", "list_to_set", "exclude", "include",
    "partition", "maplist", "foldl", "max_member", "min_member", "numlist", "atom_chars",
    "atom_codes", "atom_concat", "sub_string", "string_concat", "string_chars", "string_codes",
    "string_to_atom", "string_length", "number_string", "term_to_atom", "term_string",
    "upcase_atom", "downcase_atom", "string_lower", "string_upper", "char_code", "integer",
    "float", "atomic", "is_list", "callable", "abs", "max", "min", "once", "ignore",
    "aggregate", "limit", "offset", "distinct", "order_by", "writeln", "format_atom",
    "date_time_stamp", "parse_time", "stamp_date_time", "format_time", "keysort",
    "pairs_keys_values", "pairs_keys", "pairs_values", "transpose", "select", "selectchk",
    "subtract", "intersection", "union", "delete", "permutation", "flatten", "list_to_assoc",
    "get_assoc", "put_assoc", "atomics_to_string", "read_term_from_atom", "string_code",
    "nextto", "dif", "freeze", "when", "sumlist", "plus", "truncate", "round", "ceiling",
    "floor", "sqrt", "mod", "rem"}


def body_calls(body):
    """(name, arity) of every call in a clause body"""
    out, s = set(), _strip_quoted(body)
    for m in re.finditer(r"([a-z][A-Za-z0-9_]*)\(", s):
        depth, k = 0, m.end() - 1
        for k in range(m.end() - 1, len(s)):
            depth += (s[k] == "(") - (s[k] == ")")
            if depth == 0:
                break
        out.add((m.group(1), arity(s[m.end():k])))
    return out


def kb_text(parsed_list):
    """parsed extractions -> KB file text; every rule-head predicate tabled
    (Horn rules loop at 10x without it)."""
    facts, rules = [], []
    seen = set()
    for p in parsed_list:
        for f in p["facts"]:
            if f not in seen:
                seen.add(f)
                facts.append(f)
        for r in p["rules"]:
            if r not in seen:
                seen.add(r)
                rules.append(r)
    heads = sorted({pred_of(r) for r in rules if pred_of(r)})
    preds = sorted({pred_of(f) for f in facts if pred_of(f)} | set(heads))
    #  a rule body calling a predicate nobody wrote must fail, not raise (an
    #  existence error would take the whole query down): declare it dynamic,
    #  unless it is a builtin / library predicate
    defined = set(preds)
    for r in rules:
        for na in body_calls(r.split(":-", 1)[1]):
            if na not in defined and na[0] not in LIBRARY:
                defined.add(na)
                preds.append(na)
    out = [":- style_check(-discontiguous).", ":- style_check(-singleton)."]
    out += [f":- dynamic {n}/{a}." for n, a in preds if (n, a) not in set(heads)]
    out += [f":- table {n}/{a}." for n, a in heads]
    return "\n".join(out + facts + rules) + "\n"


def run_once(text, bodies, runner, tmp):
    """consult `text` in a fresh process, run each body; -> [(ok, sols, err)]"""
    d = tempfile.mkdtemp(dir=tmp)
    try:
        kp = os.path.join(d, "kb.pl")
        with open(kp, "w", encoding="utf-8") as f:
            f.write(text)
        pool = PrologPool(kp, runner, n=1)
        try:
            return [pool.run(b) for b in bodies]
        finally:
            pool.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ----------------------------------------------------------------------------- search tool (as kb_search.py)

FOLD = str.maketrans({"Đ": "D", "đ": "d", "Ø": "O", "ø": "o", "Ł": "L", "ł": "l", "ß": "ss",
                      "Æ": "AE", "æ": "ae", "Œ": "OE", "œ": "oe", "Þ": "Th", "þ": "th", "ı": "i"})


def stem(t):
    for suf in ("ies", "es", "s", "ed", "ing"):
        if len(t) > len(suf) + 2 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def toks(text):
    text = str(text).translate(FOLD)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return {stem(t) for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


class SearchIndex:
    """Keyword search over one KB. A keyword matches an item when every one of
    its tokens occurs among the item's tokens. ANSWER-FREE GATE: every keyword
    token must occur in the question / path text, in a predicate or rule-head
    name, or in an earlier result shown for this question; otherwise the
    keyword is REJECTED unsearched."""

    def __init__(self, parsed_list):
        self.facts, self.rules = [], []
        seen = set()
        for p in parsed_list:
            for f in p["facts"]:
                if f not in seen:
                    seen.add(f)
                    self.facts.append(f)
            for r in p["rules"]:
                if r not in seen:
                    seen.add(r)
                    self.rules.append(r)
        self.by_pred = collections.defaultdict(list)
        self.ftoks = []
        for f in self.facts:
            pa = pred_of(f)
            self.by_pred[pa].append(f)
            m = FACT_LINE.match(f)
            self.ftoks.append(toks(m.group(1)) | toks(m.group(2)) if m else toks(f))
        self.ptoks = {pa: toks(pa[0]) for pa in self.by_pred}
        self.rtoks = [(r, toks(pred_of(r)[0]) if pred_of(r) else set()) for r in self.rules]
        self.name_toks = set().union(*self.ptoks.values(), *(t for _, t in self.rtoks)) \
            if (self.ptoks or self.rtoks) else set()

    def search(self, keywords, allowed):
        """-> (result text, tokens shown). allowed: tokens the gate accepts."""
        out, shown = [], set()
        for kw in [str(k) for k in keywords][:C.MAX_KW]:
            kt = toks(kw)
            if not kt:
                continue
            if not kt <= (allowed | self.name_toks):
                out.append(f'"{kw}": REJECTED, not searched (a word is not in the question, '
                           f'a predicate name or an earlier result)')
                continue
            lines = [f'"{kw}":']
            preds = [pa for pa, t in self.ptoks.items() if kt <= t][:C.MAX_PRED]
            for pa in preds:
                ex = self.by_pred[pa][:2]
                lines.append(f"  predicate {pa[0]}/{pa[1]} ({len(self.by_pred[pa])} facts), "
                             f"e.g. {' '.join(ex)}")
            rl = [r for r, t in self.rtoks if kt <= t][:C.MAX_RULE]
            lines += [f"  rule {r}" for r in rl]
            fs = [f for f, t in zip(self.facts, self.ftoks) if kt <= t]
            lines += [f"  fact {f}" for f in fs[:C.MAX_FACT]]
            if len(fs) > C.MAX_FACT:
                lines.append(f"  ... {len(fs) - C.MAX_FACT} more facts")
            if len(lines) == 1:
                lines.append("  no match")
            out += lines
        text = "\n".join(out)
        shown = toks(text)
        return text, shown


# ----------------------------------------------------------------------------- prompts

def extract_system(spec):
    return ("You turn ONE passage of text into a Prolog knowledge base, in exactly this "
            "representation:\n\n" + spec +
            "\n\nOUTPUT: one fact or one rule per line, each ending with a full stop. No prose, "
            "no numbering, no code fences. Write down every fact the passage states, in this "
            "representation, and nothing it does not state.")


def extract_user(chunk):
    return f"[{chunk['id']}] {chunk['title']}\n{chunk['text']}"


QUERY_SYSTEM = """You write ONE Prolog query for a question, against a knowledge base (KB) you cannot see. You reach the KB only through a keyword search tool.

The KB was written in this representation:
{spec}

Its atoms follow these rules:
{canon}

PROTOCOL
- To search, reply with exactly one line: SEARCH: ["keyword", "keyword", ...] (at most 6 keywords). Use words from the question (the entity it starts from canonicalised, each relation it asks about in a few wordings an encoder might use), or names an earlier search result showed you. Never search for what you believe the answer is, or for an entity you guess but have not seen in a result: such a keyword is rejected.
- You may search at most {max_s} times. Then reply with exactly one clause:
  answer(X) :- <body>.

THE CLAUSE
- Work out from the question which lookups it needs (the entity it starts from, then the relation to follow at each hop) and translate them into goals joined on shared variables. The anchor (and any constant the question itself states) is the only entity constant; every later value comes from the KB through a variable. Never write an answer or an intermediate entity as a constant, never bind X to a constant.
- Use only predicates the searches showed you, at their arity and argument order (the last argument of a modal fact is its modality: stated, reported, planned, denied; use a variable or the value you need).
- Questions that need several lookups combined (read the question to tell which): `union` = one disjunction, each branch binding X; `compare` = bind each candidate's value from the KB, then X is the anchor whose value is earliest / latest (normalise values first, e.g. extract a year); `pairs` = X = Entity-Value, one solution per entity.
- Arithmetic, string and date steps are computed in the clause with builtins (atom_length, sub_atom, atomic_list_concat, split_string, number_codes, is, msort, ...). A count: aggregate_all(count, Goal, X).
- Allowed builtins also include comparison operators, \\+, between/3, setof/3, sort/2."""


def query_user(q):
    return f"QUESTION: {q['question']}"


def question_tokens(q):
    t = q["question"]
    return toks(t) | toks(norm_arg(q["question"]).replace("_", " "))


SEARCH_RE = re.compile(r"SEARCH:\s*(\[.*\])", re.S)


def parse_search(text):
    m = SEARCH_RE.search(text or "")
    if not m:
        return None
    try:
        kws = json.loads(m.group(1))
        return [str(k) for k in kws if str(k).strip()][:C.MAX_KW] if isinstance(kws, list) else None
    except ValueError:
        return None


def hardcoded(body, q):
    """a gold answer (or one side of an Entity: value pair) written as a
    constant that the question text does not itself state"""
    if not body:
        return False
    consts = set(re.findall(r"\b[a-z][a-z0-9_]*\b", _strip_quoted(body)))
    consts |= {norm_arg(x) for x in re.findall(r"'([^']+)'", body)}
    qtext = norm_arg(q["question"])
    for a in q["answers"]:
        for part in [a] + re.split(r":\s*", str(a)):
            at = norm_arg(part)
            if len(at) > 2 and not at.isdigit() and at in consts and at not in qtext:
                return True
    return False


# ----------------------------------------------------------------------------- OpenRouter

class Ledger:
    def __init__(self, path):
        self.path, self.d, self.lock = Path(path), jload(path, {}), threading.Lock()

    def add(self, key, usd):
        with self.lock:
            self.d[key] = self.d.get(key, 0.0) + usd

    def get(self, key):
        return self.d.get(key, 0.0)

    def save(self):
        with self.lock:
            jsave(self.path, self.d)


class OpenRouter:
    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, ledger, log):
        import requests
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY', '')}",
                               "Content-Type": "application/json", "X-Title": "openaristotle-encoder"})
        self.ledger, self.log = ledger, log

    def call(self, key, cap, model, messages, max_tokens, temperature=0.7):
        """-> text or None. key = ledger bucket; refuses once the bucket hits cap."""
        import requests
        if self.ledger.get(key) >= cap:
            raise RuntimeError(f"API cap reached for {key}: ${self.ledger.get(key):.2f} >= ${cap}")
        params = {"model": model, "messages": messages, "max_tokens": max_tokens,
                  "temperature": temperature, "usage": {"include": True},
                  "reasoning": {"enabled": False}}
        t0, err = time.time(), ""
        for attempt in range(5):
            try:
                r = self.s.post(self.URL, json=params, timeout=120)
            except requests.RequestException as e:
                err = f"connection: {str(e)[:200]}"
            else:
                if r.status_code == 200:
                    j = r.json()
                    if j.get("choices") and "error" not in j:
                        break
                    err = str(j.get("error"))[:300]
                elif r.status_code in (429, 500, 502, 503, 504, 529):
                    err = f"status {r.status_code}"
                else:
                    self.log.write({"t": int(t0), "key": key, "err": f"{r.status_code}: {r.text[:300]}"})
                    return None
            time.sleep(min(30, 2 ** attempt + random.random()))
        else:
            self.log.write({"t": int(t0), "key": key, "err": err})
            return None
        u = j.get("usage") or {}
        cost = float(u.get("cost") or 0.0)
        self.ledger.add(key, cost)
        self.log.write({"t": int(t0), "key": key, "model": model, "inp": u.get("prompt_tokens"),
                        "out": u.get("completion_tokens"), "usd": round(cost, 7),
                        "ms": int(1000 * (time.time() - t0))})
        return (j["choices"][0].get("message") or {}).get("content") or None


def pmap(fn, xs, n=None):
    with ThreadPoolExecutor(n or C.API_CONCURRENCY) as ex:
        return list(ex.map(fn, xs))

# ----------------------------------------------------------------------------- shared steps

def coverage(chunk, parsed):
    """fraction of the chunk's names (capitalised spans) and numbers that occur
    as atoms / numbers in the facts: a local, judge-free completeness signal"""
    spans = set(re.findall(r"\b[A-Z][\w'.-]*(?:\s+[A-Z][\w'.-]*){0,3}", chunk["text"]))
    want = {norm_arg(s) for s in spans if len(s) > 2} | set(re.findall(r"\b\d{2,4}\b", chunk["text"]))
    if not want:
        return None
    blob = " ".join(parsed["facts"])
    return sum(1 for w in want if w in blob) / len(want)


def query_rollouts(P, role, qs, indexes, spec, canon, n, temperature):
    """Run the search protocol for each question. indexes[i] = SearchIndex of
    question i's KB. -> per question, n trajectories {turns: [(prompt_ids,
    completion_ids)], program, searches}"""
    system = QUERY_SYSTEM.format(spec=spec, canon=canon, max_s=C.MAX_SEARCHES)
    trajs = [[{"msgs": [{"role": "system", "content": system},
                        {"role": "user", "content": query_user(q)}],
               "turns": [], "program": None, "searches": 0,
               "allowed": question_tokens(q)} for _ in range(n)] for q in qs]
    flat = [(i, j) for i in range(len(qs)) for j in range(n)]
    for rnd in range(C.MAX_SEARCHES + 1):
        todo = [(i, j) for i, j in flat if trajs[i][j]["program"] is None]
        if not todo:
            break
        prompts = [P.encode_msgs(trajs[i][j]["msgs"]) for i, j in todo]
        outs = P.generate(role, prompts, 1, temperature, C.MAX_NEW_QUERY)
        for (i, j), ids, o in zip(todo, prompts, outs):
            text, cids = o[0]
            t = trajs[i][j]
            t["turns"].append((ids, cids))
            t["msgs"].append({"role": "assistant", "content": text})
            kws = parse_search(text)
            if kws is not None and t["searches"] < C.MAX_SEARCHES and rnd < C.MAX_SEARCHES:
                res, shown = indexes[i].search(kws, t["allowed"])
                t["allowed"] |= shown
                t["searches"] += 1
                left = C.MAX_SEARCHES - t["searches"]
                t["msgs"].append({"role": "user", "content":
                                  f"RESULTS:\n{res}\n\n" + (f"You may search {left} more time(s), "
                                                           f"or write the clause." if left else
                                                           "No searches left: write the clause now.")})
            else:
                t["program"] = parse_program(text) or ""
    return trajs


def score_program(pool, body, q):
    """-> (f1, n_sols, hardcoded)"""
    if not body:
        return 0.0, 0, False
    hc = hardcoded(body, q)
    ok, sols, _ = pool.run(body)
    if not ok:
        return 0.0, 0, hc
    return (0.0 if hc else set_f1(sols, q["answers"])), len(sols), hc


def split(res):
    """n, F1, expressiveness (share of questions whose clause bound something),
    tractability (mean F1 over those)"""
    if not res:
        return {"n": 0}
    a = [r for r in res if r["n_sols"] > 0]
    return {"n": len(res), "f1": sum(r["f1"] for r in res) / len(res),
            "expressiveness": len(a) / len(res),
            "tractability": sum(r["f1"] for r in a) / len(a) if a else 0.0}



# ----------------------------------------------------------------------------- setup

def setup(need_api):
    """Install what a run needs (SWI-Prolog, the Python packages) and, on
    Colab, read OPENROUTER_API_KEY from the notebook's secrets."""
    for name, fd in (("stdout", 1), ("stderr", 2)):
        cur = getattr(sys, name)
        try:
            cur.fileno()
        except Exception:
            setattr(sys, name, _FilenoStream(cur, fd))
    if need_api and not os.environ.get("OPENROUTER_API_KEY"):
        try:
            from google.colab import userdata
            os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")
        except Exception:
            pass
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise SystemExit("set OPENROUTER_API_KEY (on Colab: a notebook secret of that name)")
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    missing = [m for m in ["vllm", "peft", "transformers", "requests"]
               if importlib.util.find_spec(m) is None]
    if missing:
        say(f"[setup] installing {' '.join(missing)}")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U"] + missing,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise RuntimeError("pip install failed")
    #  Colab's old torchao makes newer PEFT raise on LoRA creation
    if importlib.util.find_spec("torchao") is not None and os.path.exists("/content"):
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                       capture_output=True)
    if shutil.which("swipl") is None:
        if shutil.which("apt-get") is None:
            raise SystemExit("install SWI-Prolog (swipl) first: https://www.swi-prolog.org/download")
        say("[setup] installing SWI-Prolog")
        subprocess.run("apt-get -qq update > /dev/null && apt-get -qq install -y "
                       "swi-prolog-nox > /dev/null", shell=True, check=True)


class _FilenoStream:
    def __init__(self, stream, fd):
        self._s, self._fd = stream, fd

    def fileno(self):
        return self._fd

    def write(self, x):
        return self._s.write(x)

    def flush(self):
        return self._s.flush()

    def __getattr__(self, k):
        return getattr(self._s, k)


def set_log(path):
    global _LOG
    _LOG = path


def load_data(path):
    data = jload(path, None)
    if not data:
        raise SystemExit(f"missing data file {path}")
    for key in ("spec", "canon", "datasets"):
        if key not in data:
            raise SystemExit(f"{path} has no '{key}'; see the README for the format")
    return data


def preflight(runner, tmp):
    pl = run_once(kb_text([parse_extraction("p(a, b, stated).\nq(X, Y) :- p(X, Y, stated).\n"
                                            "q(X, Y) :- q(Y, X).")]),
                  ["q(a, X)", "member(X, [1, 2])", "assertz(evil(1)), X = 1"], runner, tmp)
    if not (pl[0][0] and pl[0][1] == ["b"]):
        raise SystemExit(f"Prolog self-test failed (tabled rule): {pl[0]}")
    if pl[2][0]:
        raise SystemExit("Prolog safety gate failed")
    idx = SearchIndex([parse_extraction("won(serena, wimbledon, 2016, stated).")])
    txt, _ = idx.search(["serena won", "venus"], toks("serena won"))
    if "won(serena" not in txt or "REJECTED" not in txt:
        raise SystemExit(f"search self-test failed:\n{txt}")
    say("[preflight] Prolog (tabling, safety) and search OK")
