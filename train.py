"""Train the corpus encoder and the query writer on one dataset, as in the paper:
SFT corpus encoder -> RL corpus encoder -> SFT query writer -> RL query writer,
two fresh LoRA adapters, with an evaluation of every dataset after each stage.

    python train.py --dataset tennis
    python train.py --dataset musique --out /content/drive/MyDrive/oa-encoder

Needs a GPU with about 80 GB (an A100 80GB), SWI-Prolog, and OPENROUTER_API_KEY
for the teacher and the judge. Resumable: run the same command again after a
disconnect and finished steps are skipped."""

import argparse
import traceback
from pathlib import Path

from core import Jsonl, Ledger, OpenRouter, configure, load_data, preflight, say, set_log, setup, write_runner
from pipeline import Run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="a dataset name in the data file, e.g. tennis")
    ap.add_argument("--data", default="data/data.json", help="the data file (default data/data.json)")
    ap.add_argument("--out", default="runs", help="output folder (default runs/)")
    ap.add_argument("--no-eval", action="store_true", help="skip the evaluation after each stage")
    ap.add_argument("--set", action="append", metavar="NAME=VALUE",
                    help="change a setting of class C in core.py, e.g. --set POLICY_MODEL=Qwen/Qwen3-1.7B")
    a = ap.parse_args()
    configure(a.set)
    data = load_data(a.data)
    if a.dataset not in data["datasets"]:
        raise SystemExit(f"no dataset {a.dataset}; the data file has {', '.join(data['datasets'])}")
    if not any(q.get("split") == "train" for q in data["datasets"][a.dataset]["questions"]):
        raise SystemExit(f"{a.dataset} has no question with \"split\": \"train\"")
    setup(need_api=True)
    out, tmp = Path(a.out), Path(a.out) / "_tmp"
    for p in (out / "results", tmp):
        p.mkdir(parents=True, exist_ok=True)
    set_log(out / "results" / f"events_{a.dataset}.log")
    runner = write_runner(tmp)
    preflight(runner, tmp)
    ledger = Ledger(out / "results" / f"api_ledger_{a.dataset}.json")
    orr = OpenRouter(ledger, Jsonl(out / "results" / f"api_{a.dataset}.jsonl"))
    root = out / a.dataset
    from core import jload
    if jload(root / "state.json", {}).get("done"):
        say(f"[{a.dataset}] already done: adapters in {root / 'adapters'}")
        return
    from policy import Policy
    P = Policy(tmp, train=True)
    try:
        run = Run(P, data, a.dataset, root, orr, ledger, runner, tmp, out)
        run.skip_eval = a.no_eval
        run.go()
        say(f"[{a.dataset}] adapters: {root / 'adapters' / 'rl_corpus'} and {root / 'adapters' / 'rl_query'}")
    except BaseException:
        say("CRASH:\n" + traceback.format_exc())
        print("\nStopped. Run the same command again: it resumes.")
        raise
    finally:
        ledger.save()


if __name__ == "__main__":
    main()
