"""The policy: one vLLM engine for generation and, when training, one PyTorch
copy of the model holding the two LoRA adapters (corpus encoder and query
writer)."""

import math
import re
import shutil
from pathlib import Path

from core import C, say

ADAPTERS = ("corpus", "query")


class Policy:
    """One vLLM engine for generation and one training copy holding two LoRA
    adapters. A role whose adapter is not trained yet generates with the raw
    model (no LoRA request)."""

    def __init__(self, tmp, train=True, max_lora_rank=None):
        import torch
        from vllm import LLM
        self.torch, self.tmp = torch, Path(tmp)
        say("[model] starting vLLM")
        self.llm = LLM(model=C.POLICY_MODEL, dtype=C.DTYPE, enable_lora=True,
                       max_lora_rank=max_lora_rank or C.LORA_R, max_loras=2, max_cpu_loras=4,
                       gpu_memory_utilization=C.VLLM_MEM if train else C.EVAL_VLLM_MEM,
                       max_model_len=C.MAX_MODEL_LEN, enable_prefix_caching=True, seed=C.SEED)
        self.req = {"corpus": None, "query": None}     # vLLM LoRARequest, None = raw model
        self._lid = 0
        self.active = None
        self.end = "<|im_end|>"
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(C.POLICY_MODEL)
        if not train:
            return
        import transformers
        from transformers import AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model
        say("[model] loading the training copy")
        tv = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
        dt = getattr(torch, C.DTYPE)
        dkw = {"dtype": dt} if tv >= (4, 56) else {"torch_dtype": dt}
        base = AutoModelForCausalLM.from_pretrained(C.POLICY_MODEL, attn_implementation="sdpa",
                                                    **dkw).cuda()
        base.config.use_cache = False
        self.cfg = LoraConfig(r=C.LORA_R, lora_alpha=C.LORA_ALPHA, lora_dropout=0.0, bias="none",
                              task_type="CAUSAL_LM",
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                              "gate_proj", "up_proj", "down_proj"])
        self.model = get_peft_model(base, self.cfg, adapter_name="corpus")
        self.model.add_adapter("query", self.cfg)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()
        torch.backends.cuda.matmul.allow_tf32 = True
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def use_saved(self, name, d):
        """generate as role `name` with an adapter saved in directory d
        (eval only; no training copy needed)"""
        from vllm.lora.request import LoRARequest
        self._lid += 1
        self.req[name] = LoRARequest(f"{name}_saved{self._lid}", self._lid, str(Path(d).resolve()))

    # -- adapters
    def reset(self):
        """fresh LoRAs for a new, independent run (a placeholder adapter keeps
        PEFT from ever holding none)"""
        self.model.add_adapter("_reset", self.cfg)
        self.model.set_adapter("_reset")
        for a in ADAPTERS:
            self.model.delete_adapter(a)
            self.model.add_adapter(a, self.cfg)
        self.model.set_adapter("corpus")
        self.model.delete_adapter("_reset")
        self.req = {"corpus": None, "query": None}
        self.active = None

    def activate(self, name):
        """train `name` only"""
        self.model.set_adapter(name)
        for n, p in self.model.named_parameters():
            p.requires_grad = ("lora_" in n and f".{name}." in n)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.active = name

    def save_adapter(self, name, d):
        d = Path(d)
        tmpd = self.tmp / f"save_{name}"
        shutil.rmtree(tmpd, ignore_errors=True)
        self.model.save_pretrained(str(tmpd), selected_adapters=[name])
        src = next(p.parent for p in tmpd.rglob("adapter_config.json"))
        shutil.rmtree(d, ignore_errors=True)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, d)
        shutil.rmtree(tmpd, ignore_errors=True)

    def load_adapter(self, name, d, push=True):
        """replace adapter `name` with the one saved in d (and push it to vLLM)"""
        other = [a for a in ADAPTERS if a != name][0]
        self.model.set_adapter(other)
        self.model.delete_adapter(name)
        self.model.load_adapter(str(d), adapter_name=name, is_trainable=True)
        self.active = None
        if push:
            self.sync(name)

    def sync(self, name):
        """push the training copy's `name` adapter to vLLM"""
        from vllm.lora.request import LoRARequest
        self._lid += 1
        d = self.tmp / "lora" / f"{name}_v{self._lid}"
        self.save_adapter(name, d)
        self.req[name] = LoRARequest(f"{name}_v{self._lid}", self._lid, str(d))
        for old in (self.tmp / "lora").glob(f"{name}_v*"):
            if int(old.name.rsplit("_v", 1)[1]) < self._lid - 3:
                shutil.rmtree(old, ignore_errors=True)

    # -- tokens
    def encode_msgs(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def encode_completion(self, text):
        return self.tok(text + self.end, add_special_tokens=False)["input_ids"]

    def generate(self, role, prompts, n, temperature, max_tokens):
        """prompts: token id lists -> outs[i][j] = (text, token_ids)"""
        from vllm import SamplingParams
        if not prompts:
            return []
        limit = C.MAX_MODEL_LEN - max_tokens - 8
        used = [ids if len(ids) <= limit else ids[:limit // 2] + ids[-(limit - limit // 2):]
                for ids in prompts]
        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_tokens)
        outs = self.llm.generate([{"prompt_token_ids": ids} for ids in used], sp,
                                 lora_request=self.req[role], use_tqdm=False)
        return [[(o.text, list(o.token_ids)) for o in out.outputs] for out in outs]

    # -- training (as the first Qwen study)
    def _token_logprobs(self, ids, att, cmask):
        torch = self.torch
        inner = self.model.get_base_model()
        hs = inner.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        hs, tgt, m = hs[:, :-1], ids[:, 1:], cmask[:, 1:].bool()
        rows = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(m)[m]
        h, t = hs[m], tgt[m]
        lps = []
        for s in range(0, h.shape[0], 2048):
            logits = inner.lm_head(h[s:s + 2048]).float()
            lps.append(torch.log_softmax(logits, -1).gather(-1, t[s:s + 2048, None]).squeeze(-1))
        return torch.cat(lps), rows

    def train_on(self, seqs, opt, lr):
        """seqs: [(prompt_ids, completion_ids, weight)]; loss = -sum(w logp) / completion tokens"""
        torch = self.torch
        seqs = [s for s in seqs if s[1] and abs(s[2]) > 1e-8
                and len(s[0]) + len(s[1]) <= C.MAX_MODEL_LEN]
        total = sum(len(c) for _, c, _ in seqs)
        if not total:
            return None
        for g in opt.param_groups:
            g["lr"] = lr
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
        mbs, cur, cur_max = [], [], 0
        for i in order:
            L = len(seqs[i][0]) + len(seqs[i][1])
            if cur and max(cur_max, L) * (len(cur) + 1) > C.MB_TOKENS:
                mbs.append(cur)
                cur, cur_max = [], 0
            cur.append(i)
            cur_max = max(cur_max, L)
        if cur:
            mbs.append(cur)
        self.model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum, lp_sum = 0.0, 0.0
        for mb in mbs:
            L = max(len(seqs[i][0]) + len(seqs[i][1]) for i in mb)
            ids = torch.full((len(mb), L), self.pad, dtype=torch.long)
            att = torch.zeros((len(mb), L), dtype=torch.long)
            cm = torch.zeros((len(mb), L), dtype=torch.long)
            w = torch.zeros(len(mb), dtype=torch.float32)
            for r, i in enumerate(mb):
                p, c, wt = seqs[i]
                x = p + c
                ids[r, :len(x)] = torch.tensor(x)
                att[r, :len(x)] = 1
                cm[r, len(p):len(x)] = 1
                w[r] = wt
            ids, att, cm, w = ids.cuda(), att.cuda(), cm.cuda(), w.cuda()
            with torch.autocast("cuda", dtype=getattr(torch, C.DTYPE)):
                lp, rows = self._token_logprobs(ids, att, cm)
            loss = -(lp * w[rows]).sum() / total
            loss.backward()
            loss_sum += loss.item()
            lp_sum += lp.detach().sum().item()
        gn = torch.nn.utils.clip_grad_norm_(self.params, 1.0).item()
        if not math.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            return {"loss": loss_sum, "logp": lp_sum / total, "tok": total, "gnorm": gn, "skipped": 1}
        opt.step()
        opt.zero_grad(set_to_none=True)
        return {"loss": loss_sum, "logp": lp_sum / total, "tok": total, "gnorm": gn}

    def new_opt(self, lr):
        return self.torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0)

