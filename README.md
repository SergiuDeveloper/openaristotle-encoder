<table align="center"><tr><td align="center">

### Part of [OpenAristotle](https://github.com/SergiuDeveloper/OpenAristotle) and the [Agent Knowledge Protocol](https://github.com/SergiuDeveloper/agent-knowledge-protocol)

**[🌐 AKP website](https://agent-knowledge-protocol.com)** · **[📄 Paper](https://www.alphaxiv.org/abs/2612.towards-fully-symbolic-knowledge-representation-and-reasoning-with-llms)** · **[🤗 Checkpoints](https://huggingface.co/SergiuNistor/openaristotle-encoder)** · **[🤗 Data](https://huggingface.co/datasets/SergiuNistor/openaristotle-encoder-data)**

</td></tr></table>

<h1 align="center">OpenAristotle Encoder</h1>

This repo trains and evaluates Qwen3-4B-Instruct, as in the paper
[Towards Fully Symbolic Knowledge Representation and Reasoning with Large Language Models](https://www.alphaxiv.org/abs/2612.towards-fully-symbolic-knowledge-representation-and-reasoning-with-llms).
The model learns two roles, each with its own LoRA adapter:

- **Corpus encoder:** turns a passage into Prolog facts and rules.
- **Query writer:** searches those facts by keyword, then writes one Prolog clause that answers the question.

The base model is [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), which downloads on
the first run. `data/data.json` holds the paper's data: five corpora with their questions and train / test splits.

## On Hugging Face

- **Trained checkpoints:** [huggingface.co/SergiuNistor/openaristotle-encoder](https://huggingface.co/SergiuNistor/openaristotle-encoder)
- **Dataset:** [huggingface.co/datasets/SergiuNistor/openaristotle-encoder-data](https://huggingface.co/datasets/SergiuNistor/openaristotle-encoder-data)

## Evaluate (Colab)

Use an A100 or L4 runtime. On a T4, add `--set DTYPE=float16`. No API key is needed.

```python
!git clone https://github.com/SergiuDeveloper/openaristotle-encoder
%cd openaristotle-encoder
!pip install -q -r requirements.txt
!python eval.py
```

That evaluates the base model.

### The trained checkpoints

`checkpoints/` holds the paper's trained adapters, one pair per training dataset, stored with Git LFS. They are also on
Hugging Face at [SergiuNistor/openaristotle-encoder](https://huggingface.co/SergiuNistor/openaristotle-encoder), and the data at
[SergiuNistor/openaristotle-encoder-data](https://huggingface.co/datasets/SergiuNistor/openaristotle-encoder-data).

| Trained on | Corpus encoder | Query writer |
|---|---|---|
| WikiTennis | `checkpoints/tennis/corpus_encoder` | `checkpoints/tennis/query_writer` |
| MuSiQue | `checkpoints/musique/corpus_encoder` | `checkpoints/musique/query_writer` |
| 2WikiMultiHopQA | `checkpoints/2wiki/corpus_encoder` | `checkpoints/2wiki/query_writer` |
| MoreHopQA | `checkpoints/morehop/corpus_encoder` | `checkpoints/morehop/query_writer` |

Each folder is a LoRA adapter (about 264 MB) for `Qwen/Qwen3-4B-Instruct-2507`, after both SFT and RL. Clone with Git LFS
installed to get the weights; Colab has it. To fetch only one pair:

```python
!GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/SergiuDeveloper/openaristotle-encoder
%cd openaristotle-encoder
!git lfs pull --include "checkpoints/tennis/*"
```

Or from Hugging Face:

```python
!hf download SergiuNistor/openaristotle-encoder --include "tennis/*" --local-dir checkpoints
```

Evaluate one pair on every dataset:

```python
!python eval.py --corpus checkpoints/tennis/corpus_encoder --query checkpoints/tennis/query_writer --name tennis
```

All four, one after another:

```python
for d in ["tennis", "musique", "2wiki", "morehop"]:
    !python eval.py --corpus checkpoints/{d}/corpus_encoder --query checkpoints/{d}/query_writer --name {d}
```

Each adapter also works alone: pass only `--corpus` or only `--query`, and the other role uses the base model.

Your own runs write their adapters to `runs/<dataset>/adapters/rl_corpus` and `rl_query`. Evaluate them the same way.

- **Scores printed:** F1, expressiveness (the share of questions answered), tractability (the F1 of the questions answered), and F1 on the held-out test questions.
- **Per-question detail:** goes to `evals/`.
- **Fewer datasets:** `--datasets tennis,musique` evaluates only those.

## Train

Training needs:
- an A100 80GB;
- an [OpenRouter](https://openrouter.ai) key in `OPENROUTER_API_KEY`, which on Colab is a notebook secret of that name. It pays the teacher and the judge, both Claude Haiku 5.5. Each run is capped at $18.

```bash
pip install -r requirements.txt
python train.py --dataset tennis      # or musique, 2wiki, morehop
```

- **What a run does:** SFT corpus encoder, RL corpus encoder, SFT query writer, RL query writer, with an eval after each stage.
- **Time:** about 6 to 12 hours.
- **Resuming:** run the same command again and it picks up where it stopped. On Colab, add `--out /content/drive/MyDrive/runs`.
- **Output:** the adapters go to `runs/<dataset>/adapters/rl_corpus` and `rl_query`.

## How training works

Each run trains on one dataset. Two fresh LoRA adapters are trained on Qwen3-4B-Instruct, one per role, in four
stages, always in this order:

1. **SFT, corpus encoder.**
   - The teacher, Claude Haiku 5.5, encodes every passage of the corpus into Prolog facts.
   - The encoder learns to copy those encodings.
2. **RL, corpus encoder (GRPO).** Each step:
   - 16 passages are drawn, half of them evidence for a training question and half distractors.
   - The encoder writes 8 encodings of each one.
   - Each encoding replaces the teacher's facts for its passage. Then the teacher's reference clause for every training question that needs the passage is run against the result.
   - Reward = answer F1 + 0.3 × coverage of the passage's names and numbers − 0.5 × the share of lines that do not parse − 0.5 × the share of facts the judge finds unsupported by the passage − 0.3 if the encoding is empty.
3. **SFT, query writer.**
   - The trained encoder builds the knowledge base.
   - The teacher answers each training question over it, with the same keyword search the query writer will use.
   - The dialogues whose final clause returns a correct answer are kept, with up to five tries per question. The query writer learns to copy them.
4. **RL, query writer (GRPO).** Each step:
   - 16 training questions are drawn, with 8 search dialogues each.
   - Reward = answer F1 − 0.5 if the clause writes a gold answer as a constant − 0.1 if there is no clause.

GRPO here uses no KL term and no clipping: each sample is weighted by its reward minus the mean of its group.

**The search the query writer uses.** It never sees the knowledge base itself. It may search it by keyword at most twice,
and each search returns the matching predicates, rules and facts. A keyword is rejected unless each of its words occurs
in the question, in a predicate name or in an earlier result, so the writer cannot search for an answer it guesses.
Then it must write `answer(X) :- ...`.

**The knowledge base.** Facts and Horn rules follow the paper's modal semantics: the last argument of each fact says
whether the text states, reports, plans or denies it. Each corpus is ten times larger than its questions need, so
most passages are distractors.

**Settings**, all in class `C` in `core.py`:
- **LoRA:** rank 32, α 64, dropout 0, on every attention and MLP projection.
- **SFT:** 3 epochs at learning rate 1e-4, with warmup and cosine decay, and 32k tokens per step.
- **RL:** learning rate 1e-5; 150 steps for the encoder, 120 for the query writer.
- **Held-out questions:** questions marked `test` never enter training: not the teacher data, not the reference clauses and not the rewards.

## Change the model, the teacher or a setting

Every setting is in class `C` in `core.py`. Override any of them with `--set`:

```bash
python train.py --dataset tennis --set POLICY_MODEL=Qwen/Qwen3-1.7B
python train.py --dataset tennis --set TEACHER_MODEL=anthropic/claude-sonnet-5.5 --set JUDGE_MODEL=anthropic/claude-sonnet-5.5
python train.py --dataset tennis --set LORA_R=16 --set LORA_ALPHA=32
python eval.py --set POLICY_MODEL=Qwen/Qwen3-1.7B
```

- **The model:** any Hugging Face chat model that vLLM serves.
- **The teacher and the judge:** any OpenRouter model id.

## Change the data

Pass `--data my_data.json` in this shape:

```json
{
  "spec": "how facts are written, with an example",
  "canon": "how constants are spelled",
  "datasets": {
    "my_corpus": {
      "chunks": [{"id": "c001", "title": "Li Na", "text": "Li Na (born 26 February 1982) is ..."}],
      "questions": [{"id": "q001", "question": "...", "answers": ["Hsieh Su-wei"],
                     "evidence": ["c001"], "hops": 2, "split": "train"}]
    }
  }
}
```

- **`split`:** `train` or `test`. Only `train` questions are trained on.
- **`evidence`:** the passages a question needs. Every other passage is a distractor.

## License

The code is under the MIT License. The passages come from Wikipedia (CC BY-SA 4.0). The questions come from
[MuSiQue](https://github.com/StonyBrookNLP/musique), [2WikiMultihopQA](https://github.com/Alab-NII/2wikimultihop),
[MoreHopQA](https://github.com/Alab-NII/morehopqa) and [FanOutQA](https://github.com/zhudotexe/fanoutqa), each under its own license.
