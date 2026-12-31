"""One training run (Run.go: SFT corpus encoder, RL corpus encoder, SFT query
writer, RL query writer, with an evaluation after each stage) and the
evaluation itself (Run.evaluate), shared by train.py and eval.py."""

import collections
import math
import json
import random
import re
import time
from pathlib import Path

from core import (C, Jsonl, PrologPool, SearchIndex, QUERY_SYSTEM, coverage, extract_system,
                  extract_user, hardcoded, jload, jsave, kb_text, parse_extraction,
                  parse_program, parse_search, pmap, query_rollouts, query_user,
                  question_tokens, run_once, say, score_program, set_f1, split)


class Run:
    """Everything for one dataset run d (or the raw eval, d = None)."""

    def __init__(self, P, data, d, root, orr, ledger, runner, tmp, out):
        self.P, self.data, self.d, self.orr, self.ledger = P, data, d, orr, ledger
        self.out = Path(out)
        self.datasets = list(data["datasets"])
        self.runner, self.tmp = runner, Path(tmp)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = jload(self.root / "state.json", {})
        self.metrics = Jsonl(self.root / "metrics.jsonl")
        self.samples = Jsonl(self.root / "samples.jsonl")
        self.spec, self.canon = data["spec"], data["canon"]
        self.esys = extract_system(self.spec)
        if d:
            self.chunks = {c["id"]: c for c in data["datasets"][d]["chunks"]}
            #  d's training questions: its single-query set and its
            #  multi-query set over the same corpus
            self.qs = [q for q in (data["datasets"][d]["questions"]
                                   + data["datasets"][d].get("mq_questions", []))
                       if q.get("split") == "train"]
        self.rng = random.Random(f"{C.SEED}-{d}")

    def save_state(self):
        jsave(self.root / "state.json", self.state)
        self.metrics.flush()
        self.samples.flush()
        self.ledger.save()

    def key(self, kind):
        return f"{self.d}:{kind}"

    # ---------------------------------------------------------------- encode / eval
    def encode_corpus(self, ds, tag):
        """greedy extraction of every chunk of dataset ds with the current
        corpus role; cached on Drive under tag"""
        p = self.out / "kb_cache" / tag / f"{ds}.json"
        got = jload(p, None)
        if got:
            return got
        chunks = self.data["datasets"][ds]["chunks"]
        prompts = [self.P.encode_msgs([{"role": "system", "content": self.esys},
                                       {"role": "user", "content": extract_user(c)}])
                   for c in chunks]
        outs = self.P.generate("corpus", prompts, 1, 0.0, C.MAX_NEW_EXTRACT)
        got = {c["id"]: parse_extraction(o[0][0]) for c, o in zip(chunks, outs)}
        jsave(p, got)
        return got

    def evaluate(self, ckpt, corpus_tag):
        """Every eval set, d's included: each dataset's 10x corpus is encoded
        with the current corpus role, then its single-query set (and, where it
        has one, its multi-query set) is answered greedily with the current
        query role. Logged to Drive:
          results/evals.jsonl   one summary row per (run, checkpoint, set):
                                F1, expressiveness, tractability overall and
                                by hops, by sub-query count, by (k, hops), by
                                combine; KB size; leak and search counts
          runs/<run>/evals/<ckpt>_<set>.json   every question: its program,
                                the whole search dialogue, solutions, F1
          kb_cache/<tag>/<dataset>.json         the KB itself, per chunk"""
        done = self.state.setdefault("evals_done", [])
        if ckpt in done or getattr(self, "skip_eval", False):
            return
        say(f"[{self.d or 'raw'}] eval {ckpt}")
        ev = Jsonl(self.out / "results" / "evals.jsonl")
        for ds in self.datasets:
            t0 = time.time()
            kb = self.encode_corpus(ds, corpus_tag)
            parsed = list(kb.values())
            kp = self.tmp / f"eval_{ds}.pl"
            kp.write_text(kb_text(parsed), encoding="utf-8")
            pool = PrologPool(str(kp), self.runner)
            idx = SearchIndex(parsed)
            for kind, key in (("single", "questions"), ("multi", "mq_questions")):
                qs = self.data["datasets"][ds].get(key) or []
                if not qs:
                    continue
                name = ds if kind == "single" else f"mq_{ds}"
                trajs = query_rollouts(self.P, "query", qs, [idx] * len(qs), self.spec,
                                       self.canon, 1, 0.0)
                res = []
                for q, t in zip(qs, trajs):
                    t = t[0]
                    body = t["program"]
                    hc = hardcoded(body, q) if body else False
                    ok, sols, err = pool.run(body) if body else (False, [], "no clause")
                    f1 = 0.0 if (hc or not ok) else set_f1(sols, q["answers"])
                    res.append({"id": q["id"], "hops": q["hops"], "queries": q.get("queries", 1),
                                "combine": q.get("combine", "single"), "split": q.get("split", "unseen"), "f1": f1,
                                "n_sols": len(sols) if ok else 0, "sols": sols[:20],
                                "status": ("no clause" if not body else "error: " + err if not ok
                                           else "abstained" if not sols else "answered"),
                                "hardcoded": hc, "searches": t["searches"], "program": body or "",
                                "dialogue": [m["content"] for m in t["msgs"][1:]]})
                row = {"t": int(time.time()), "run": self.d or "raw", "ckpt": ckpt,
                       "set": name, "dataset": ds, "kind": kind, "in_domain": ds == self.d,
                       **split(res),
                       "by_hop": {h: split([r for r in res if r["hops"] == h])
                                  for h in sorted({r["hops"] for r in res})},
                       "by_queries": {k: split([r for r in res if r["queries"] == k])
                                      for k in sorted({r["queries"] for r in res})},
                       "by_queries_hops": {f"{k}:{h}": split([r for r in res if r["queries"] == k
                                                               and r["hops"] == h])
                                           for k, h in sorted({(r["queries"], r["hops"])
                                                               for r in res})},
                       "by_split": {g: split([r for r in res if r["split"] == g])
                                    for g in sorted({r["split"] for r in res})},
                       "by_combine": {c: split([r for r in res if r["combine"] == c])
                                      for c in sorted({r["combine"] for r in res})},
                       "status": dict(collections.Counter(r["status"].split(":")[0] for r in res)),
                       "hardcoded": sum(r["hardcoded"] for r in res),
                       "mean_searches": sum(r["searches"] for r in res) / len(res),
                       "kb_facts": sum(len(p["facts"]) for p in parsed),
                       "kb_rules": sum(len(p["rules"]) for p in parsed),
                       "kb_bad_lines": sum(p["bad"] for p in parsed),
                       "secs": int(time.time() - t0)}
                jsave(self.root / "evals" / f"{ckpt}_{name}.json", res)
                ev.write(row)
                ev.flush()
                say(f"  {name:11} F1 {row['f1']:.3f}  expr {row['expressiveness']:.3f}  "
                    f"tract {row['tractability']:.3f}  ({row['kb_facts']} facts, {row['secs']}s)")
            pool.close()
        done.append(ckpt)
        self.save_state()

    # ---------------------------------------------------------------- SFT
    def sft(self, name, examples, phase):
        """examples: [(prompt_ids, completion_ids)]; resumable per epoch"""
        P = self.P
        P.activate(name)
        opt = P.new_opt(C.SFT_LR)
        prog = self.state.setdefault(f"{phase}_progress", {"epoch": 0})
        ck = self.root / "adapters" / f"{phase}_ckpt"
        if prog["epoch"] and (ck / "adapter_config.json").exists():
            P.load_adapter(name, ck, push=False)
            P.activate(name)
            opt = P.new_opt(C.SFT_LR)
            say(f"[{self.d}] {phase}: resuming at epoch {prog['epoch']}")

        def batches(epoch):
            idx = list(range(len(examples)))
            random.Random(f"{C.SEED}-{phase}-{epoch}").shuffle(idx)
            out, cur, n = [], [], 0
            for i in idx:
                L = len(examples[i][0]) + len(examples[i][1])
                if cur and n + L > C.SFT_STEP_TOKENS:
                    out.append(cur)
                    cur, n = [], 0
                cur.append(i)
                n += L
            return out + ([cur] if cur else [])

        per = len(batches(0))
        total = per * C.SFT_EPOCHS
        say(f"[{self.d}] {phase}: {len(examples)} examples, {per} steps/epoch x {C.SFT_EPOCHS}")
        while prog["epoch"] < C.SFT_EPOCHS:
            for b, bl in enumerate(batches(prog["epoch"])):
                g = prog["epoch"] * per + b
                lr = C.SFT_LR * min(1.0, (g + 1) / 10) * \
                    (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * g / max(1, total))))
                st = P.train_on([(examples[i][0], examples[i][1], 1.0) for i in bl], opt, lr)
                if st:
                    self.metrics.write({"t": int(time.time()), "phase": phase, "step": g,
                                        "epoch": prog["epoch"], "lr": lr,
                                        "loss": round(-st["logp"], 4),
                                        "gnorm": round(st["gnorm"], 4), "tok": st["tok"]})
            prog["epoch"] += 1
            P.save_adapter(name, ck)
            self.save_state()
        P.save_adapter(name, self.root / "adapters" / phase)
        P.sync(name)

    # ---------------------------------------------------------------- teacher data
    def teacher_extractions(self):
        """The teacher extracts every chunk of d (2 tries if the first has no valid line)"""
        path = self.root / "teacher_extract.json"
        got = jload(path, {})
        todo = [c for c in self.chunks.values() if c["id"] not in got]
        if todo:
            say(f"[{self.d}] teacher extraction of {len(todo)} chunks")

            def one(c):
                for _ in range(2):
                    t = self.orr.call(self.key("teacher"), C.TEACHER_CAP, C.TEACHER_MODEL,
                                      [{"role": "system", "content": self.esys},
                                       {"role": "user", "content": extract_user(c)}],
                                      C.MAX_NEW_EXTRACT, 0.3)
                    if t and parse_extraction(t)["facts"]:
                        return c["id"], t
                return c["id"], None
            for i in range(0, len(todo), 64):
                for cid, t in pmap(one, todo[i:i + 64]):
                    if t:
                        got[cid] = t
                jsave(path, got)
                self.ledger.save()
        return got

    def reference_programs(self, tparsed):
        """The teacher writes, per question of d, a clause over the facts of its
        evidence chunks (teacher KB); retried until it binds the gold. These
        fixed programs score the corpus encoder's samples during RL."""
        path = self.root / "reference_programs.json"
        got = jload(path, {})
        keep = {q["id"] for q in self.qs}
        got = {k: v for k, v in got.items() if k in keep}
        todo = [q for q in self.qs if q["id"] not in got]
        if not todo:
            return got
        say(f"[{self.d}] reference programs for {len(todo)} questions")
        system = (QUERY_SYSTEM.format(spec=self.spec, canon=self.canon, max_s=0)
                  .split("PROTOCOL")[0] + "You are given the relevant KB facts directly. Reply with "
                  "exactly one clause: answer(X) :- <body>.\n\nTHE CLAUSE" +
                  QUERY_SYSTEM.split("THE CLAUSE")[1].replace("\\\\", "\\"))

        def one(q):
            parts = [tparsed[e] for e in q["evidence"] if e in tparsed]
            text = kb_text(parts)
            facts = "\n".join(f for p in parts for f in p["facts"] + p["rules"])[:24000]
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": query_user(q) + f"\n\nKB FACTS:\n{facts}"}]
            for _ in range(C.TEACHER_ROUNDS):
                t = self.orr.call(self.key("teacher"), C.TEACHER_CAP, C.TEACHER_MODEL, msgs, 600, 0.7)
                body = parse_program(t or "")
                if not body:
                    msgs += [{"role": "assistant", "content": t or ""},
                             {"role": "user", "content": "Reply with exactly one clause answer(X) :- ... ."}]
                    continue
                if hardcoded(body, q):
                    msgs += [{"role": "assistant", "content": t},
                             {"role": "user", "content": "That clause writes a value the KB should "
                              "supply as a constant. Reach it through a variable."}]
                    continue
                (ok, sols, err), = run_once(text, [body], self.runner, self.tmp)
                if ok and set_f1(sols, q["answers"]) > 0:
                    return q["id"], body
                hint = ("it binds nothing" if ok and not sols else
                        f"it fails ({err[:80]})" if not ok else "it does not return the right answer")
                msgs += [{"role": "assistant", "content": t},
                         {"role": "user", "content": f"Executed against the KB, {hint}. Try again."}]
            return q["id"], None
        for qid, body in pmap(one, todo):
            got[qid] = body
        jsave(path, got)
        self.ledger.save()
        n_ok = sum(1 for v in got.values() if v)
        say(f"[{self.d}] reference programs: {n_ok}/{len(got)} bind the gold")
        return got

    def teacher_queries(self, idx, pool):
        """The teacher runs the same search protocol over the RL'd corpus encoder's KB
        of d; trajectories are kept when the clause binds the gold, retried up
        to TEACHER_ROUNDS times."""
        path = self.root / "teacher_queries.json"
        got = jload(path, {})
        todo = [q for q in self.qs if q["id"] not in got]
        if not todo:
            return got
        say(f"[{self.d}] teacher query trajectories for {len(todo)} questions")
        system = QUERY_SYSTEM.format(spec=self.spec, canon=self.canon, max_s=C.MAX_SEARCHES)

        def one(q):
            for _ in range(C.TEACHER_ROUNDS):
                msgs = [{"role": "system", "content": system}, {"role": "user", "content": query_user(q)}]
                allowed, searches, body = question_tokens(q), 0, None
                for rnd in range(C.MAX_SEARCHES + 1):
                    t = self.orr.call(self.key("teacher"), C.TEACHER_CAP, C.TEACHER_MODEL, msgs,
                                      C.MAX_NEW_QUERY, 0.8) or ""
                    msgs.append({"role": "assistant", "content": t})
                    kws = parse_search(t)
                    if kws is not None and searches < C.MAX_SEARCHES:
                        res, shown = idx.search(kws, allowed)
                        allowed |= shown
                        searches += 1
                        left = C.MAX_SEARCHES - searches
                        msgs.append({"role": "user", "content": f"RESULTS:\n{res}\n\n" + (
                            f"You may search {left} more time(s), or write the clause." if left
                            else "No searches left: write the clause now.")})
                        continue
                    body = parse_program(t)
                    break
                if body and not hardcoded(body, q):
                    ok, sols, _ = pool.run(body)
                    if ok and set_f1(sols, q["answers"]) > 0:
                        return q["id"], msgs
            return q["id"], None
        for qid, msgs in pmap(one, todo):
            got[qid] = msgs
        jsave(path, got)
        self.ledger.save()
        say(f"[{self.d}] teacher queries: {sum(1 for v in got.values() if v)}/{len(got)} bind the gold")
        return got

    # ---------------------------------------------------------------- judge
    def judge_flags(self, chunk, facts):
        """-> set of facts the judge says the passage does not support"""
        if not facts:
            return set()
        facts = facts[:120]
        listing = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(facts))
        t = self.orr.call(self.key("judge"), C.JUDGE_CAP, C.JUDGE_MODEL, [
            {"role": "system", "content": "You check Prolog facts against a passage. A fact is "
             "SUPPORTED if the passage states it (modality tags: stated, reported, planned, "
             "denied). Reply with a JSON list of the numbers of the UNSUPPORTED facts, e.g. [2, 7], "
             "or [] if all are supported. Nothing else."},
            {"role": "user", "content": f"PASSAGE:\n{extract_user(chunk)}\n\nFACTS:\n{listing}"}],
            200, 0.0)
        try:
            nums = json.loads(re.search(r"\[.*?\]", t or "", re.S).group(0))
            return {facts[i - 1] for i in nums if isinstance(i, int) and 0 < i <= len(facts)}
        except Exception:
            return set()

    # ---------------------------------------------------------------- RL corpus
    def rl_corpus(self, tparsed, refs):
        P = self.P
        P.activate("corpus")
        opt = P.new_opt(C.RL_LR)
        step = self.state.get("rl_corpus_step", 0)
        ck = self.root / "adapters" / "rl_corpus_ckpt"
        if step and (ck / "adapter_config.json").exists():
            P.load_adapter("corpus", ck)
            P.activate("corpus")
            opt = P.new_opt(C.RL_LR)
            say(f"[{self.d}] rl_corpus: resuming at step {step}")
        by_chunk = collections.defaultdict(list)
        for q in self.qs:
            if refs.get(q["id"]):
                for e in q["evidence"]:
                    by_chunk[e].append(q)
        evid = sorted({e for q in self.qs for e in q["evidence"]})
        distract = sorted(set(self.chunks) - set(evid))
        last_ck = time.time()
        while step < C.RL_CORPUS_STEPS:
            rng = random.Random(f"{C.SEED}-{self.d}-rlc-{step}")
            half = C.CHUNKS_PER_STEP // 2
            pick = rng.sample(evid, min(half, len(evid))) + rng.sample(distract, C.CHUNKS_PER_STEP - min(half, len(evid)))
            chs = [self.chunks[c] for c in pick]
            t0 = time.time()
            prompts = [P.encode_msgs([{"role": "system", "content": self.esys},
                                      {"role": "user", "content": extract_user(c)}]) for c in chs]
            outs = P.generate("corpus", prompts, C.GROUP, 1.0, C.MAX_NEW_EXTRACT)
            parsed = [[parse_extraction(t) for t, _ in o] for o in outs]
            t_gen = time.time() - t0
            #  QA: each sample replaces its chunk's teacher facts in the KB of
            #  every question that chunk is evidence for; the question's fixed
            #  reference program is run on it
            jobs, where = [], []
            for ci, c in enumerate(chs):
                for g in range(C.GROUP):
                    for q in by_chunk.get(c["id"], []):
                        parts = [parsed[ci][g]] + [tparsed[e] for e in q["evidence"]
                                                   if e != c["id"] and e in tparsed]
                        jobs.append((kb_text(parts), refs[q["id"]], q))
                        where.append((ci, g))
            t1 = time.time()
            res = pmap(lambda j: run_once(j[0], [j[1]], self.runner, self.tmp)[0], jobs, C.PL_POOL * 2)
            qa = collections.defaultdict(list)
            for (ci, g), (ok, sols, _), j in zip(where, res, jobs):
                qa[(ci, g)].append(set_f1(sols, j[2]["answers"]) if ok else 0.0)
            t_pl = time.time() - t1
            t1 = time.time()
            flags = pmap(lambda ci: self.judge_flags(chs[ci], sorted(
                {f for g in range(C.GROUP) for f in parsed[ci][g]["facts"]})), range(len(chs)))
            t_judge = time.time() - t1
            seqs, R_all, active, stats = [], [], 0, collections.Counter()
            for ci, c in enumerate(chs):
                Rs = []
                for g in range(C.GROUP):
                    p = parsed[ci][g]
                    nf = len(p["facts"])
                    inv = p["bad"] / max(1, p["lines"])
                    fl = sum(1 for f in p["facts"] if f in flags[ci]) / max(1, nf)
                    cov = coverage(c, p)
                    q_ = sum(qa[(ci, g)]) / len(qa[(ci, g)]) if qa[(ci, g)] else 0.0
                    r = q_ - C.INVALID_PENALTY * inv - C.FLAG_PENALTY * fl
                    r += C.COVERAGE_BONUS * (cov or 0.0)
                    if not nf and not p["rules"]:
                        r -= C.EMPTY_PENALTY
                    Rs.append(r)
                    stats["qa"] += q_
                    stats["inv"] += inv
                    stats["flag"] += fl
                    stats["cov"] += cov or 0.0
                    stats["facts"] += nf
                    stats["rules"] += len(p["rules"])
                mean = sum(Rs) / len(Rs)
                R_all += Rs
                if max(Rs) - min(Rs) > 1e-6:
                    active += 1
                    seqs += [(prompts[ci], outs[ci][g][1], Rs[g] - mean) for g in range(C.GROUP)]
            t1 = time.time()
            st = P.train_on(seqs, opt, C.RL_LR)
            P.sync("corpus")
            nS = len(chs) * C.GROUP
            m = {"t": int(time.time()), "phase": "rl_corpus", "step": step,
                 "reward": sum(R_all) / len(R_all), "qa_f1": stats["qa"] / nS,
                 "invalid_frac": stats["inv"] / nS, "flag_rate": stats["flag"] / nS,
                 "coverage": stats["cov"] / nS, "facts_per_chunk": stats["facts"] / nS,
                 "rules_per_chunk": stats["rules"] / nS, "groups_active": active / len(chs),
                 "t_gen": round(t_gen, 1), "t_prolog": round(t_pl, 1), "t_judge": round(t_judge, 1),
                 "t_train": round(time.time() - t1, 1)}
            if st:
                m.update(loss=st["loss"], gnorm=st["gnorm"], tok=st["tok"])
            self.metrics.write(m)
            if step % 25 == 0:
                self.samples.write({"phase": "rl_corpus", "step": step, "chunk": chs[0]["id"],
                                    "output": outs[0][0][0][:2000], "reward": R_all[0]})
            step += 1
            self.state["rl_corpus_step"] = step
            if time.time() - last_ck > C.CKPT_EVERY_S:
                P.save_adapter("corpus", ck)
                self.save_state()
                last_ck = time.time()
        P.save_adapter("corpus", self.root / "adapters" / "rl_corpus")
        self.save_state()

    # ---------------------------------------------------------------- RL query
    def rl_query(self, idx, pool):
        P = self.P
        P.activate("query")
        opt = P.new_opt(C.RL_LR)
        step = self.state.get("rl_query_step", 0)
        ck = self.root / "adapters" / "rl_query_ckpt"
        if step and (ck / "adapter_config.json").exists():
            P.load_adapter("query", ck)
            P.activate("query")
            opt = P.new_opt(C.RL_LR)
            say(f"[{self.d}] rl_query: resuming at step {step}")
        last_ck = time.time()
        while step < C.RL_QUERY_STEPS:
            rng = random.Random(f"{C.SEED}-{self.d}-rlq-{step}")
            qs = rng.sample(self.qs, min(C.QUESTIONS_PER_STEP, len(self.qs)))
            t0 = time.time()
            trajs = query_rollouts(P, "query", qs, [idx] * len(qs), self.spec, self.canon, C.GROUP, 1.0)
            t_gen = time.time() - t0
            seqs, R_all, active, st_ = [], [], 0, collections.Counter()
            for q, ts in zip(qs, trajs):
                Rs = []
                for t in ts:
                    f1, ns, hc = score_program(pool, t["program"], q)
                    r = f1 - (C.HARDCODE_PENALTY if hc else 0.0) - \
                        (C.BAD_PROGRAM_PENALTY if not t["program"] else 0.0)
                    Rs.append(r)
                    st_["f1"] += f1
                    st_["answered"] += ns > 0
                    st_["hc"] += hc
                    st_["bad"] += not t["program"]
                    st_["searches"] += t["searches"]
                mean = sum(Rs) / len(Rs)
                R_all += Rs
                if max(Rs) - min(Rs) > 1e-6:
                    active += 1
                    for t, r in zip(ts, Rs):
                        seqs += [(p, c, r - mean) for p, c in t["turns"]]
            t1 = time.time()
            st = P.train_on(seqs, opt, C.RL_LR)
            P.sync("query")
            nS = len(qs) * C.GROUP
            m = {"t": int(time.time()), "phase": "rl_query", "step": step,
                 "reward": sum(R_all) / len(R_all), "qa_f1": st_["f1"] / nS,
                 "expressiveness": st_["answered"] / nS, "hardcoded_rate": st_["hc"] / nS,
                 "no_clause_rate": st_["bad"] / nS, "searches": st_["searches"] / nS,
                 "groups_active": active / len(qs), "t_gen": round(t_gen, 1),
                 "t_train": round(time.time() - t1, 1)}
            if st:
                m.update(loss=st["loss"], gnorm=st["gnorm"], tok=st["tok"])
            self.metrics.write(m)
            if step % 25 == 0:
                t = trajs[0][0]
                self.samples.write({"phase": "rl_query", "step": step, "q": qs[0]["id"],
                                    "dialogue": [x["content"][:1500] for x in t["msgs"][1:]],
                                    "reward": R_all[0]})
            step += 1
            self.state["rl_query_step"] = step
            if time.time() - last_ck > C.CKPT_EVERY_S:
                P.save_adapter("query", ck)
                self.save_state()
                last_ck = time.time()
        P.save_adapter("query", self.root / "adapters" / "rl_query")
        self.save_state()

    # ---------------------------------------------------------------- the run
    def go(self):
        P, S, d = self.P, self.state, self.d
        A = self.root / "adapters"
        tag = lambda stage: f"{d}_{stage}"
        say(f"========== run {d} ==========")
        # 1. SFT corpus encoder on the teacher's extractions of d's chunks
        if not S.get("sft_corpus_done"):
            tex = self.teacher_extractions()
            exs = [(P.encode_msgs([{"role": "system", "content": self.esys},
                                   {"role": "user", "content": extract_user(self.chunks[cid])}]),
                    P.encode_completion(t)) for cid, t in tex.items()]
            self.sft("corpus", exs, "sft_corpus")
            S["sft_corpus_done"] = True
            self.save_state()
        else:
            P.load_adapter("corpus", A / ("rl_corpus" if S.get("rl_corpus_done") else "sft_corpus"))
        if S.get("sft_query_done"):
            P.load_adapter("query", A / ("rl_query" if S.get("rl_query_done") else "sft_query"))
        self.evaluate("sft_corpus", tag("sft_corpus"))
        # 2. RL corpus encoder
        if not S.get("rl_corpus_done"):
            if not S.get("rl_corpus_step"):
                P.load_adapter("corpus", A / "sft_corpus")
            tparsed = {cid: parse_extraction(t) for cid, t in self.teacher_extractions().items()}
            refs = self.reference_programs(tparsed)
            self.rl_corpus(tparsed, refs)
            S["rl_corpus_done"] = True
            self.save_state()
            P.load_adapter("corpus", A / "rl_corpus")
        self.evaluate("rl_corpus", tag("rl_corpus"))
        # the corpus encoder is final from here: d's KB, for the query side
        kb = self.encode_corpus(d, tag("rl_corpus"))
        parsed = list(kb.values())
        kp = self.tmp / f"train_{d}.pl"
        kp.write_text(kb_text(parsed), encoding="utf-8")
        pool, idx = PrologPool(str(kp), self.runner), SearchIndex(parsed)
        # 3. SFT query writer on the teacher's gold-binding search trajectories
        if not S.get("sft_query_done"):
            tq = self.teacher_queries(idx, pool)
            exs = []
            for msgs in tq.values():
                if not msgs:
                    continue
                for i, m in enumerate(msgs):
                    if m["role"] == "assistant":
                        exs.append((P.encode_msgs(msgs[:i]), P.encode_completion(m["content"])))
            if exs:
                self.sft("query", exs, "sft_query")
            else:
                say(f"[{d}] no teacher query bound the gold; query SFT skipped")
                P.save_adapter("query", A / "sft_query")
            S["sft_query_done"] = True
            self.save_state()
        self.evaluate("sft_query", tag("rl_corpus"))
        # 4. RL query encoder
        if not S.get("rl_query_done"):
            if not S.get("rl_query_step"):
                P.load_adapter("query", A / "sft_query")
            self.rl_query(idx, pool)
            S["rl_query_done"] = True
            self.save_state()
            P.load_adapter("query", A / "rl_query")
        self.evaluate("rl_query", tag("rl_corpus"))
        pool.close()
        S["done"] = True
        self.save_state()
        say(f"[{d}] DONE. API: teacher ${self.ledger.get(self.key('teacher')):.2f}, "
            f"judge ${self.ledger.get(self.key('judge')):.2f}")
