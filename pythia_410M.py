import math, shutil
import torch
import pandas as pd
from transformers import GPTNeoXForCausalLM, AutoTokenizer

device = "cpu"
name = "EleutherAI/pythia-410m"
tok = AutoTokenizer.from_pretrained(name)

def word_surprisal(context, word, model):
    """Surprisal (bits) of `word` coming right after `context`.
    Adds up the token surprisals if the word splits into several tokens."""
    ctx_ids = tok("<|endoftext|>" + context).input_ids
    word_ids = tok(" " + word).input_ids          # leading space = new word
    ids = torch.tensor([ctx_ids + word_ids]).to(device)
    with torch.no_grad():
        logprobs = torch.log_softmax(model(ids).logits, dim=-1)
    total = 0.0
    for k, wid in enumerate(word_ids):
        pos = len(ctx_ids) + k
        total += -logprobs[0, pos - 1, wid].item() / math.log(2)
    return total

stimuli = pd.read_csv("garden_path_stimuli.csv", sep=None, engine="python")
print("Loaded", len(stimuli), "sentences")

# 13 checkpoints, denser early in training where the biggest changes happen
steps = [1, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 10000, 20000, 75000, 143000]

rows = []
for step in steps:
    print(f"Loading step{step}...")
    m = GPTNeoXForCausalLM.from_pretrained(
        name, revision=f"step{step}", cache_dir="./pythia_cache"
    ).to(device).eval()
    for _, r in stimuli.iterrows():
        crit = word_surprisal(r["prefix"], r["critical_word"], m)
        spill = word_surprisal(r["prefix"] + " " + r["critical_word"], r["spillover_word"], m)
        rows.append({
            "step": step,
            "item_id": r["item_id"],
            "frame_id": r["frame_id"],
            "verb": r["verb"],
            "verb_bias": r["verb_bias"],
            "has_that": r["has_that"],
            "condition": r["condition"],
            "bias_score": r["bias_score"],
            "crit_surprisal": crit,
            "spill_surprisal": spill,
        })
    del m
    shutil.rmtree("./pythia_cache", ignore_errors=True)

pd.DataFrame(rows).to_csv("surprisal_by_checkpoint.csv", index=False)
print("Done! Saved surprisal_by_checkpoint.csv")