"""CPU smoke test: runs every stage end-to-end with a tiny random Llama, a locally
trained tokenizer, a fake TopK SAE and synthetic benchmark datasets.
Numbers are meaningless; this only checks that the pipeline runs.

    python tests/smoke.py [--sae none]
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from datasets import Dataset, DatasetDict

import run as R
from jist import data as D


def tiny_model(tmp):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    texts = [e.system + " " + e.user for e in D.build_episodes(8, 3, 2)] + [r["text"] for r in D.build_attribute_texts()]
    specials = ["<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<pad>"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=600, special_tokens=specials,
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<|begin_of_text|>", eos_token="<|eot_id|>",
                                  pad_token="<pad>")
    tok.chat_template = ("{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n"
                         "{{ m['content'] }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}"
                         "<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg)
    d = os.path.join(tmp, "tiny")
    m.save_pretrained(d)
    tok.save_pretrained(d)
    return d


def fake_sae(tmp, D_=64, M_=512, layers=range(4)):
    from safetensors.torch import save_file
    root = os.path.join(tmp, "sae")
    for l in layers:
        d = os.path.join(root, f"layers.{l}")
        os.makedirs(d, exist_ok=True)
        g = torch.Generator().manual_seed(l)
        W = torch.randn(M_, D_, generator=g) / D_ ** 0.5
        save_file({"encoder.weight": W.clone(), "encoder.bias": torch.zeros(M_), "W_dec": W.clone(),
                   "b_dec": torch.zeros(D_)}, os.path.join(d, "sae.safetensors"))
        json.dump({"k": 16}, open(os.path.join(d, "cfg.json"), "w"))
    return root


def fake_datasets():
    mm = [dict(question=f"Q{i}?", choices=["a", "b", "c", "d"], answer=i % 4, subject="math") for i in range(20)]
    hs = [dict(ctx=f"ctx {i}", endings=["one", "two", "three", "four"], label=str(i % 4)) for i in range(20)]
    gs = [dict(question=f"What is {i}+1?", answer=f"{i}+1={i + 1}\n#### {i + 1}") for i in range(20)]

    def load_dataset(name, *a, split=None, **k):
        if "mmlu" in name:
            return Dataset.from_list(mm)
        if "hellaswag" in name:
            return Dataset.from_list(hs)
        if "gsm8k" in name:
            return DatasetDict(train=Dataset.from_list(gs), test=Dataset.from_list(gs))
        raise ValueError(name)
    import datasets
    datasets.load_dataset = load_dataset


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae", default="fake")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp()
    fake_datasets()
    mdir = tiny_model(tmp)
    cfg = R.Cfg(**R.PROFILES["smoke"])
    cfg.model = mdir
    cfg.sae = fake_sae(tmp) if a.sae == "fake" else "none"
    out = os.path.join(tmp, "results")
    run = R.Run(cfg, out)
    for s in R.STAGES:
        run.log("== stage", s)
        getattr(run, f"stage_{s}")()
    print("SMOKE OK ->", out)
    print(open(os.path.join(out, "report", "summary.md")).read()[:3000])
    if not a.keep:
        shutil.rmtree(tmp)
