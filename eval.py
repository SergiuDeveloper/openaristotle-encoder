"""Evaluate the base model, or trained adapters, on every dataset of the data file.

For each dataset, the corpus encoder turns its passages into a Prolog knowledge
base, then the query writer answers each question by searching that knowledge
base and writing one clause, which SWI-Prolog runs. Greedy decoding throughout.
Scores: F1, expressiveness (share of questions whose clause binds an answer) and
tractability (mean F1 over those), overall and by train / test split.

    python eval.py                                   # the base model
    python eval.py --corpus runs/tennis/adapters/rl_corpus --query runs/tennis/adapters/rl_query

Needs a GPU (an A100 or L4 on Colab) and SWI-Prolog. No API key."""

import argparse
import json
from pathlib import Path

from core import C, Ledger, configure, load_data, preflight, say, set_log, setup, write_runner, read_jsonl
from pipeline import Run


def adapter_rank(d):
    cfg = Path(d) / "adapter_config.json"
    if not cfg.exists():
        raise SystemExit(f"{d} is not a LoRA adapter folder (no adapter_config.json)")
    return json.loads(cfg.read_text())["r"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", help="corpus encoder adapter folder (default: the base model)")
    ap.add_argument("--query", help="query writer adapter folder (default: the base model)")
    ap.add_argument("--data", default="data/data.json", help="the data file (default data/data.json)")
    ap.add_argument("--datasets", help="comma-separated datasets to evaluate (default: all)")
    ap.add_argument("--name", help="a name for this evaluation (default: from the adapters)")
    ap.add_argument("--out", default="evals", help="output folder (default evals/)")
    ap.add_argument("--set", action="append", metavar="NAME=VALUE",
                    help="change a setting of class C in core.py, e.g. --set POLICY_MODEL=Qwen/Qwen3-1.7B")
    a = ap.parse_args()
    configure(a.set)
    data = load_data(a.data)
    if a.datasets:
        keep = [d.strip() for d in a.datasets.split(",")]
        unknown = [d for d in keep if d not in data["datasets"]]
        if unknown:
            raise SystemExit(f"no dataset {', '.join(unknown)}; the data file has {', '.join(data['datasets'])}")
        data = dict(data, datasets={d: data["datasets"][d] for d in keep})
    name = a.name or "_".join(Path(p).parent.parent.name + "-" + Path(p).name if p else "base"
                              for p in (a.corpus, a.query))
    setup(need_api=False)
    out, tmp = Path(a.out), Path(a.out) / "_tmp"
    for p in (out / "results", tmp):
        p.mkdir(parents=True, exist_ok=True)
    set_log(out / "results" / f"events_{name}.log")
    runner = write_runner(tmp)
    preflight(runner, tmp)
    ranks = [adapter_rank(p) for p in (a.corpus, a.query) if p]
    from policy import Policy
    P = Policy(tmp, train=False, max_lora_rank=max(ranks + [C.LORA_R]))
    if a.corpus:
        P.use_saved("corpus", a.corpus)
    if a.query:
        P.use_saved("query", a.query)
    run = Run(P, data, None, out / name, None, Ledger(out / name / "ledger.json"), runner, tmp, out)
    run.evaluate(name, name)
    rows = [r for r in read_jsonl(out / "results" / "evals.jsonl") if r["ckpt"] == name]
    say(f"\n{'set':12} {'n':>4} {'F1':>6} {'expr':>6} {'tract':>6}   test F1")
    for r in rows:
        test = r.get("by_split", {}).get("test", {})
        say(f"{r['set']:12} {r['n']:>4} {r['f1']:6.3f} {r['expressiveness']:6.3f} {r['tractability']:6.3f}"
            f"   {test['f1']:.3f}" if test.get("n") else
            f"{r['set']:12} {r['n']:>4} {r['f1']:6.3f} {r['expressiveness']:6.3f} {r['tractability']:6.3f}")
    say(f"every question, with its search dialogue and clause: {out / name / 'evals'}")


if __name__ == "__main__":
    main()
