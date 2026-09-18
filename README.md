# Fair Fact-Checking: Measuring and Closing the Cross-Lingual Gap in LLM Factual Judgement

Code for the paper. A language model asked whether a factual claim is true answers more
accurately in English than in the same claim's other-language form. This repository
measures that gap across models and languages, and implements a closed-form correction
applied to the residual stream at inference time, with no training and no weight changes.

*The paper link will be added here on publication.*

---

## What is here

```
src/
  build_bmlama_dataset.py   build the parallel true/false set from BMLAMA-53
  run_lookup.py             the method: per-language layer sweep, shift + rotation, controls
  run_arms.py               the control suite: 13 arms, all fitted and scored identically
  find_flips.py             claims judged correctly in English and wrongly elsewhere
  prep_incline_data.py      rebuild the evaluation and alignment data a baseline needs
  collect_lsi.py            aggregate one baseline's multiple-choice results
  collect_oe.py             aggregate the same baseline's open-ended results
  collect_incline.py        aggregate the other baseline's sigma sweep
baselines/
  patch_incline.py          make a baseline's released code runnable (see Baselines)
  patch_incline2.py
  patch_incline3.py
```

No result files are included. Every number in the paper is produced by running the code
below; the scripts write their own JSON outputs.

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is required. Memory depends on the model: roughly 2x parameters in bytes for
bf16/fp16, or use `--load_4bit` for the largest ones. The 70B-class models were run on a
single 96 GB card in 4-bit.

Models are pulled from the HuggingFace Hub. Some are gated and need an approved account:

```bash
export HF_TOKEN=...          # only for gated repositories
```

## 1. Build the dataset

```bash
python src/build_bmlama_dataset.py
```

Reads BMLAMA-53 and writes `data/bmlama_multi.json`: parallel claims in the languages the
study uses, balanced true/false, each source fact used once. The script documents why one
BMLAMA relation is excluded — it is dense enough that a sampled distractor is usually also
true, which would mislabel a large share of the false items.

The claims themselves are not redistributed here; the builder reconstructs them from the
original release so that BMLAMA's terms and attribution are preserved.

## 2. Measure the gap and close it

```bash
python src/run_lookup.py \
    --model <hf-model-id> --tag <short-name> \
    --data data/bmlama_multi.json \
    --step 2 --depth 3 --seeds 3 --bs 24
```

For each non-English language this sweeps the full stack, choosing layers on a held-out
inner fold, fits the shift and rotation in closed form, and stacks up to `--depth` layers
sequentially. The held-out half is scored exactly once, at the end.

| flag | meaning |
|---|---|
| `--step` | sweep every n-th layer (2 = full resolution; 3 for very deep models) |
| `--depth` | how many layers to stack per language |
| `--seeds` | scrambled-correspondence control repeats |
| `--load_4bit` | quantise, for models that will not fit otherwise |
| `--save_weights` | also write the fitted matrices to `.npz` |

Writes `results/lookup_<tag>.json`: the chosen layers per language, held-out scores before
and after, and the control.

## 3. Run the control suite

```bash
python src/run_arms.py \
    --model <hf-model-id> --tag <short-name> \
    --data data/bmlama_multi.json --depth 2 --seeds 3
```

Reproduces the layers chosen in step 2, then evaluates every arm at those layers: the
method, its two halves, an unconstrained least-squares map, scrambled correspondence,
random rotation, random shift, random shift and rotation, the correct map at the wrong
layer, the inverse map applied to English, and two English-to-English nulls.

Writes `results/arms_<tag>.json`.

## 4. Qualitative flips

```bash
python src/find_flips.py --model <hf-model-id> --tag <short-name>
```

Finds claims the model judges correctly in English and wrongly in another language, with
both texts and both margins. Writes `results/flips_<tag>.json`.

## Baselines

Two inference-time baselines are compared against. Neither is redistributed here — clone
them from their own repositories and apply the patches in `baselines/`.

`patch_incline*.py` exist because the released code of one baseline does not execute as
published. In order, they:

1. make the corpus directory and language list selectable, and record the sweep to JSON —
   the code hardcodes a parallel corpus that the repository does not ship;
2. remap two hooked module names that exist in no public version of the model, and fix a
   return-arity mismatch between the capture functions and all three of their call sites;
3. restore float32 loading, which that code assumes via a `torch_dtype=None` default whose
   meaning changed in later versions of `transformers`.

The patches change no part of the method: the only values consumed downstream are the MLP
outputs, captured exactly as before.

`prep_incline_data.py` rebuilds the evaluation set and a parallel corpus for the alignment
fit. The evaluation set is reconstructed with an assertion that all languages share one
label vector and that the English source aligns row-for-row, so the reconstruction is
checked rather than assumed.

## Reproducing the tables

`collect_lsi.py`, `collect_oe.py` and `collect_incline.py` aggregate baseline outputs.
The main and control tables are produced from the `results/*.json` written above.

## Notes on cost

The layer sweep dominates. A 7B model over seven languages at `--step 2 --depth 3` takes a
few hours on one GPU; 70B-class models in 4-bit take substantially longer, and `--step 3`
trades sweep resolution for time on the deepest stacks. Runs are independent per model and
parallelise across GPUs.

## Licence

See `LICENSE`. The datasets and baseline repositories carry their own terms; follow those
at their source.
