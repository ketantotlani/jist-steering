"""Model loading, residual-stream hooks, batched generation and activation capture."""
from __future__ import annotations

import contextlib
import math
from typing import Callable, Dict, List, Optional

import torch


# --------------------------------------------------------------------------
# Thermal throttling for laptops. Environment variables:
#   JIST_DUTY      fraction of wall time the GPU may be busy (default 1.0 = no throttle);
#                  e.g. 0.5 sleeps as long as each batch took.
#   JIST_MAX_TEMP  if set (deg C), pause whenever the GPU is at or above it until it
#                  cools 10 degrees below (needs nvidia-smi; ignored if unavailable).
# --------------------------------------------------------------------------
import os as _os
import subprocess as _sp
import time as _time

_last = {"t": None, "temp_check": 0.0, "nvsmi": True}


def _gpu_temp():
    if not _last["nvsmi"]:
        return None
    try:
        out = _sp.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                      capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return int(out[0])
    except Exception:
        _last["nvsmi"] = False
        return None


def throttle():
    """Call after each GPU batch."""
    now = _time.time()
    duty = float(_os.environ.get("JIST_DUTY", "1.0"))
    if _last["t"] is not None and 0 < duty < 1:
        _time.sleep(min(60.0, (now - _last["t"]) * (1 / duty - 1)))
    maxt = _os.environ.get("JIST_MAX_TEMP")
    if maxt and _time.time() - _last["temp_check"] > 15:
        _last["temp_check"] = _time.time()
        t = _gpu_temp()
        if t is not None and t >= int(maxt):
            print(f"[throttle] GPU at {t}C, cooling down...", flush=True)
            while t is not None and t > int(maxt) - 10:
                _time.sleep(10)
                t = _gpu_temp()
    _last["t"] = _time.time()


def load_model(name: str, dtype: str = "bfloat16", quant: str = "none", device_map="auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(device_map=device_map)
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    elif quant == "8bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    # bf16 activations in every case: Gemma overflows in fp16 (bnb's default compute dtype)
    kw["dtype"] = getattr(torch, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
    except (ValueError, KeyError):
        # multimodal checkpoints such as google/gemma-3-4b-it
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, **kw)
    model.eval()
    return model, tok


def text_config(model):
    c = model.config
    return getattr(c, "text_config", None) or c


def decoder_layers(model):
    """Decoder blocks of the language model (Llama: model.model.layers;
    Gemma 3 multimodal: model.model.language_model.layers, or older layouts)."""
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers",
                 "model.language_model.model.layers", "language_model.layers"):
        obj = model
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    raise AttributeError("could not find decoder layers")


def hidden_size(model):
    return text_config(model).hidden_size


def num_layers(model):
    return len(decoder_layers(model))


def model_device(model):
    return next(model.parameters()).device


# --------------------------------------------------------------------------
# Steering hooks
# --------------------------------------------------------------------------

class Steerer:
    """Applies per-layer edits to the residual stream (output of decoder block).

    edits: {layer_idx: fn(h_float32[B,T,D]) -> h_float32}
    token_mode:
      * "gen_only" (default): during prefill (T > 1) edit only the final prompt
        position (or positions selected by `edit_mask`); during cached decoding
        (T == 1) edit every generated token. Leaves BOS attention sinks and
        prompt context untouched.
      * "skip_bos": edit all non-pad positions except the first non-pad (BOS)
        token in each sequence.
      * "all": legacy behaviour — edit every token position including BOS.
    """

    def __init__(self, model, edits: Dict[int, Callable], token_mode: str = "gen_only",
                 prompt_len: Optional[int] = None, edit_mask: Optional[torch.Tensor] = None,
                 attention_mask: Optional[torch.Tensor] = None, ramp_tokens: int = 0):
        self.model = model
        self.edits = edits
        self.token_mode = token_mode
        self.prompt_len = prompt_len
        self.edit_mask = edit_mask
        self.attention_mask = attention_mask
        self.ramp_tokens = ramp_tokens
        self._step_by_layer: Dict[int, int] = {}
        self.handles = []

    def _masked_apply(self, li: int, h_f32: torch.Tensor, fn: Callable) -> torch.Tensor:
        B, T, _ = h_f32.shape
        if self.edit_mask is not None and self.token_mode != "all":
            m = self.edit_mask.to(h_f32.device, torch.float32)
            if m.shape[1] == T:
                delta = fn(h_f32) - h_f32
                return h_f32 + m[..., None] * delta
        if self.token_mode == "all":
            return fn(h_f32)
        if self.token_mode == "skip_bos":
            if T == 1:
                return fn(h_f32)
            m = torch.ones((B, T), device=h_f32.device, dtype=torch.float32)
            if self.attention_mask is not None and self.attention_mask.shape[1] == T:
                att = self.attention_mask.to(h_f32.device)
                m = att.float()
                first = att.float().argmax(1)
                m[torch.arange(B, device=h_f32.device), first] = 0.0
            else:
                m[:, 0] = 0.0
            delta = fn(h_f32) - h_f32
            return h_f32 + m[..., None] * delta
        if self.token_mode == "gen_only":
            if T == 1:
                step = self._step_by_layer.get(li, 0) + 1
                self._step_by_layer[li] = step
                scale = min(1.0, step / self.ramp_tokens) if self.ramp_tokens > 0 else 1.0
                if scale >= 1.0:
                    return fn(h_f32)
                return h_f32 + scale * (fn(h_f32) - h_f32)
            start = (self.prompt_len - 1) if (self.prompt_len is not None and T > self.prompt_len) else (T - 1)
            out = h_f32.clone()
            sub = h_f32[:, start:, :]
            if self.ramp_tokens > 0 and T <= (self.prompt_len or T):
                scale = min(1.0, 1.0 / self.ramp_tokens)
                out[:, start:, :] = sub + scale * (fn(sub) - sub)
            else:
                out[:, start:, :] = fn(sub)
            return out
        raise ValueError(f"Unknown token_mode: {self.token_mode}")

    def _make_hook(self, li: int, fn: Callable):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                h = output[0]
                h2 = self._masked_apply(li, h.float(), fn).to(h.dtype)
                return (h2,) + tuple(output[1:])
            return self._masked_apply(li, output.float(), fn).to(output.dtype)
        return hook

    def __enter__(self):
        layers = decoder_layers(self.model)
        self._step_by_layer = {}
        for li, fn in self.edits.items():
            self.handles.append(layers[li].register_forward_hook(self._make_hook(li, fn)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []


def maybe_steer(model, edits, token_mode: str = "gen_only", prompt_len: Optional[int] = None,
                edit_mask: Optional[torch.Tensor] = None, attention_mask: Optional[torch.Tensor] = None,
                ramp_tokens: int = 0):
    if not edits:
        return contextlib.nullcontext()
    return Steerer(model, edits, token_mode=token_mode, prompt_len=prompt_len,
                   edit_mask=edit_mask, attention_mask=attention_mask, ramp_tokens=ramp_tokens)


# --------------------------------------------------------------------------
# Prompt formatting
# --------------------------------------------------------------------------

def chat_prompt(tok, system: str, user: str) -> str:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

@torch.no_grad()
def generate(model, tok, prompts: List[str], edits=None, max_new_tokens=256, temperature=0.7, top_p=0.9,
             batch_size=32, seed=0, desc=None, token_mode: str = "gen_only", ramp_tokens: int = 0) -> List[str]:
    from tqdm import tqdm
    outs = []
    dev = model_device(model)
    rng_iter = range(0, len(prompts), batch_size)
    for bi, i in enumerate(tqdm(rng_iter, desc=desc, leave=False)):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        torch.manual_seed(seed * 100003 + bi)
        with maybe_steer(model, edits, token_mode=token_mode, prompt_len=enc["input_ids"].shape[1],
                         attention_mask=enc["attention_mask"], ramp_tokens=ramp_tokens):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                 temperature=temperature if temperature > 0 else None,
                                 top_p=top_p if temperature > 0 else None,
                                 pad_token_id=tok.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True).strip())
        throttle()
    return outs


# --------------------------------------------------------------------------
# Activation capture
# --------------------------------------------------------------------------

@torch.no_grad()
def mean_acts(model, tok, prefixes: List[str], continuations: List[str], layers: List[int],
              edits=None, batch_size=16, max_len=1024, token_mode: str = "gen_only") -> Dict[int, torch.Tensor]:
    """Mean residual-stream activation over the tokens of each continuation
    (or the whole text when prefix==''), at the *output* of each layer in
    `layers`, after any steering edits. Returns {layer: [N, D] float32 cpu}."""
    dev = model_device(model)
    res = {l: [] for l in layers}
    cache = {}
    handles = []
    for l in layers:
        def mk(l):
            def hook(m, i, o):
                cache[l] = (o[0] if isinstance(o, tuple) else o)
            return hook
        handles.append(decoder_layers(model)[l].register_forward_hook(mk(l)))
    # capture hooks are registered first, steering hooks after; to capture
    # *post-edit* activations we register steering inside and re-read output.
    try:
        for i in range(0, len(prefixes), batch_size):
            P = prefixes[i:i + batch_size]
            C = continuations[i:i + batch_size]
            ids, masks = [], []
            for p, c in zip(P, C):
                pi = tok(p, add_special_tokens=False)["input_ids"] if p else []
                ci = tok(c, add_special_tokens=False)["input_ids"]
                if not p and tok.bos_token_id is not None:
                    pi = [tok.bos_token_id]
                seq = (pi + ci)[:max_len]
                m = ([0] * len(pi) + [1] * len(ci))[:max_len]
                if sum(m) == 0:
                    m[-1] = 1
                ids.append(seq)
                masks.append(m)
            L = max(len(s) for s in ids)
            inp = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(ids), L), dtype=torch.long)
            sel = torch.zeros((len(ids), L), dtype=torch.float32)
            for j, (s, m) in enumerate(zip(ids, masks)):
                inp[j, L - len(s):] = torch.tensor(s)
                att[j, L - len(s):] = 1
                sel[j, L - len(s):] = torch.tensor(m, dtype=torch.float32)
            inp, att, sel = inp.to(dev), att.to(dev), sel.to(dev)
            edit_mask = sel if token_mode == "gen_only" else None
            with maybe_steer(model, edits, token_mode=token_mode, edit_mask=edit_mask, attention_mask=att):
                model(input_ids=inp, attention_mask=att)
            for l in layers:
                h = cache[l].float()
                if edits and l in edits:
                    # forward hooks run in registration order: capture hook saw
                    # the pre-edit output, so apply the same masked edit here.
                    if token_mode == "all":
                        h = edits[l](h)
                    elif token_mode == "gen_only":
                        h = h + sel[..., None] * (edits[l](h) - h)
                    else:
                        m_nb = att.float().clone()
                        first = att.float().argmax(1)
                        m_nb[torch.arange(len(ids), device=dev), first] = 0.0
                        h = h + m_nb[..., None] * (edits[l](h) - h)
                mean = (h * sel[..., None]).sum(1) / sel.sum(1, keepdim=True)
                res[l].append(mean.cpu())
            throttle()
    finally:
        for h in handles:
            h.remove()
    return {l: torch.cat(v) for l, v in res.items()}


@torch.no_grad()
def token_logprob_choice(model, tok, prompts: List[str], choices: List[str], edits=None, batch_size=16,
                         token_mode: str = "gen_only"):
    """Next-token probabilities over single-token `choices` (e.g. ' A',' B'...). Returns [N, C]."""
    dev = model_device(model)
    choice_ids = [tok(c, add_special_tokens=False)["input_ids"][-1] for c in choices]
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with maybe_steer(model, edits, token_mode=token_mode, prompt_len=enc["input_ids"].shape[1],
                         attention_mask=enc["attention_mask"]):
            # only the last position: full-sequence logits over Gemma's 262k vocab do not fit in 8 GB
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        out.append(torch.softmax(logits[:, choice_ids], -1).cpu())
        throttle()
    return torch.cat(out)


@torch.no_grad()
def continuation_logprobs(model, tok, contexts: List[str], conts: List[str], edits=None, batch_size=16,
                          normalize=True, token_mode: str = "gen_only"):
    """Sum (or length-normalised mean) log-prob of each continuation given its context."""
    dev = model_device(model)
    out = []
    for i in range(0, len(contexts), batch_size):
        ids, starts = [], []
        for c, x in zip(contexts[i:i + batch_size], conts[i:i + batch_size]):
            ci = tok(c, add_special_tokens=False)["input_ids"]
            xi = tok(x, add_special_tokens=False)["input_ids"]
            if tok.bos_token_id is not None and (not ci or ci[0] != tok.bos_token_id):
                ci = [tok.bos_token_id] + ci
            ids.append(ci + xi)
            starts.append((len(ci), len(xi)))
        L = max(len(s) for s in ids)
        inp = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(inp)
        cmask = torch.zeros((len(ids), L), dtype=torch.float32)
        for j, (s, (a, b)) in enumerate(zip(ids, starts)):
            inp[j, L - len(s):] = torch.tensor(s)
            att[j, L - len(s):] = 1
            # steer from the final context token predicting the first continuation token onward
            c_start = max(L - len(s) + 1, L - b - 1)
            cmask[j, c_start:] = 1.0
        inp, att, cmask = inp.to(dev), att.to(dev), cmask.to(dev)
        # left padding puts every continuation at the end, so only the last K positions are needed
        K = max(b for _, b in starts) + 1
        edit_mask = cmask if token_mode == "gen_only" else None
        with maybe_steer(model, edits, token_mode=token_mode, edit_mask=edit_mask, attention_mask=att):
            logits = model(input_ids=inp, attention_mask=att, logits_to_keep=K).logits  # [B, K, V]
        for j, (s, (a, b)) in enumerate(zip(ids, starts)):
            tgt = inp[j, L - b:]
            pred = torch.log_softmax(logits[j, K - 1 - b: K - 1].float(), -1)
            v = pred.gather(-1, tgt[:, None]).squeeze(-1).sum().item()
            out.append(v / max(b, 1) if normalize else v)
        throttle()
    return out


@torch.no_grad()
def perplexity(model, tok, prompts: List[str], responses: List[str], batch_size=16):
    """Reference-model (unsteered) perplexity of each response given its prompt."""
    lps = continuation_logprobs(model, tok, prompts, [r if r else " " for r in responses], None, batch_size, True)
    return [math.exp(-x) for x in lps]
