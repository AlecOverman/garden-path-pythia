# When Does a Language Model Learn Garden-Path Effects?

**Verb bias across training in Pythia-410M**

Alec Overman · NLP 270, UC Santa Cruz · December 2026 · [Read the paper (PDF)](paper/Overman_2026_garden_path_pythia.pdf)

Earlier work tests language models on garden-path sentences only after training is finished. This project asks *when during training* a model starts to show garden-path effects, and whether it picks up the basic effect before it learns that some verbs make the garden path worse than others.

> *The manager accepted the report **was** flawed.*

Readers first take "the report" as the thing that was accepted. Then "was" forces them to re-read it as the start of a new clause. This effect is stronger after verbs that usually take a direct object (DO-bias, like *accepted*) than after verbs that usually take a clause (SC-bias, like *believed*).

## Key findings

![Garden-path effect across training](figures/gp_effect_by_checkpoint.png)

- **Steps 1–256:** no garden-path effect for either verb type.
- **Step 512:** a garden-path effect appears for both verb types (about 1.6–1.9 bits), with no difference between them.
- **Step 1,000:** the verb-bias difference appears, with a larger effect after DO-bias verbs (paired *t*(15) = 5.01, Holm-corrected *p* = .001). In a bootstrap over sentence frames, the verb-bias effect appeared after the basic effect in 98% of samples.
- **Late in training:** the DO-bias effect peaks at step 20,000 (6.69 bits) and then drops to 5.12 bits by step 143,000. This fits the finding of Oh & Schuler (2023) that models drift away from humanlike expectations with more training.
- Each verb's bias score from Garnsey et al. (1997) predicts the size of its effect (*r* = .74 at step 5,000). This holds when the verb's preference for "that" is controlled for.

![Bias score vs. garden-path effect](figures/figure2_bias_scatter.png)

## Method in brief

- **Model:** [EleutherAI/pythia-410m](https://huggingface.co/EleutherAI/pythia-410m) at 13 checkpoints (steps 1 to 143,000)
- **Stimuli:** 16 sentence frames, each used with one DO-bias and one SC-bias verb from Garnsey et al. (1997), with and without "that" (64 sentences in total)
- **Measure:** the garden-path effect is the surprisal (in bits) of "was" without "that" minus its surprisal with "that"
- **Statistics:** paired *t*-tests by frame with Holm correction, correlations with bias score, a bootstrap of when each effect first appears, and a regression controlling for that-preference

## Repository contents

| File | What it is |
|---|---|
| `garden_path_stimuli.csv` | The 64 stimulus sentences, with Garnsey et al. (1997) norm values for each verb |
| `pythia_410M.py` | Computes surprisal at "was" and at the next word for every sentence at every checkpoint |
| `analyze.py` | Computes the garden-path effect for each item, writes summary tables, and makes Figure 1 |
| `stats_tests.py` | All statistical tests reported in the paper |
| `make_figure2.py` | Makes Figure 2 (bias score vs. garden-path effect) |
| `surprisal_by_checkpoint.csv` | Output of `pythia_410M.py` |
| `gp_effect_by_item.csv`, `gp_effect_summary.csv` | Outputs of `analyze.py` |
| `figures/` | Figures 1 and 2 |
| `paper/` | The full write-up |

## How to reproduce

```bash
pip install -r requirements.txt

python pythia_410M.py     # slow: downloads 13 checkpoints (~1 GB each) and runs on CPU
python analyze.py         # garden-path effects + Figure 1
python stats_tests.py     # statistical tests
python make_figure2.py    # Figure 2
```

The surprisal results are already included, so you can skip the first step and start at `analyze.py`. `pythia_410M.py` deletes each checkpoint after using it to save disk space.

## Limitations and next steps

- The bias scores come from human norms, not from Pythia's training data. A planned follow-up is a norming study using the model itself: have it complete "The manager assumed the…" at each checkpoint and measure how often it continues with an object versus a clause.
- Only one model size and 16 verb pairs were tested. Running the same sentences on other Pythia sizes would show whether the timing holds.
- The 0.5-bit cutoff for deciding when an effect appears was my own choice.

## References

- Biderman, S., et al. (2023). Pythia: A suite for analyzing large language models across training and scaling. *ICML*.
- Garnsey, S. M., Pearlmutter, N. J., Myers, E., & Lotocky, M. A. (1997). The contributions of verb bias and plausibility to the comprehension of temporarily ambiguous sentences. *Journal of Memory and Language, 37*(1), 58–93.
- Oh, B.-D., & Schuler, W. (2023). Transformer-based language model surprisal predicts human reading times best with about two billion training tokens. *Findings of EMNLP*.

The full reference list is in the paper.
