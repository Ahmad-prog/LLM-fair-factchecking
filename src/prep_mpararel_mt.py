#!/usr/bin/env python3
"""Stage 5 separate mParaRel datasets, one per MT system.

Reads the original coastalcph/mpararel GitHub repo (cloned to
data/mpararel_github) to identify which MT system produced each template,
then creates separate Arrow datasets that LSI's data_loader can consume.

Each dataset has the same facts but only templates from one MT system.
This lets us measure whether the cross-lingual gap varies by translation
quality and whether RoSh's correction is consistent across MT systems.
"""
import os, sys, json, glob, re
from collections import defaultdict
from datasets import Dataset, load_from_disk

REPO = "data/mpararel_github/data/translations"
MT_SYSTEMS = ["pararel_bing", "pararel_google", "pararel_m2m100_big",
              "pararel_mbart50_en2m", "pararel_opus_mt"]
MT_SHORT = {
    "pararel_bing": "bing",
    "pararel_google": "google",
    "pararel_m2m100_big": "m2m100",
    "pararel_mbart50_en2m": "mbart50",
    "pararel_opus_mt": "opus",
}
LANGS_GITHUB = {"en", "ar", "nl", "ru", "zh"}  # codes in GitHub repo
LANGS_STAGED = {"en", "ar", "nl", "ru", "zh-hans"}  # codes in staged dataset
# GitHub uses "zh", staged uses "zh-hans"
GITHUB_TO_STAGED = {"zh": "zh-hans"}
STAGED_TO_GITHUB = {"zh-hans": "zh"}


def normalize(t):
    """Normalize template for matching: lowercase placeholders, strip trailing period."""
    t = t.replace("[x]", "[X]").replace("[y]", "[Y]")
    t = t.rstrip(". ")
    return t


# Step 1: Build mapping (lang, relation, normalized_template) -> mt_system
print("Building template -> MT system mapping...")
tmpl_to_mt = {}  # (lang, relation, norm_template) -> mt_system
for mt_dir in MT_SYSTEMS:
    mt_name = MT_SHORT[mt_dir]
    base = os.path.join(REPO, mt_dir)
    for lang_code in os.listdir(base):
        if lang_code not in LANGS_GITHUB:
            continue
        # Use staged lang code for the key
        staged_code = GITHUB_TO_STAGED.get(lang_code, lang_code)
        lang_dir = os.path.join(base, lang_code)
        if not os.path.isdir(lang_dir):
            continue
        for jf in glob.glob(os.path.join(lang_dir, "*.jsonl")):
            rel = os.path.splitext(os.path.basename(jf))[0]
            with open(jf) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    pattern = obj.get("pattern", "")
                    norm = normalize(pattern)
                    key = (staged_code, rel, norm)
                    tmpl_to_mt[key] = mt_name

print(f"  {len(tmpl_to_mt)} template entries")

# Step 2: Load staged mParaRel and tag each row
print("Loading staged mParaRel...")
ds = load_from_disk("baselines/LSI/data/mpararel")
print(f"  {len(ds)} rows")

# LSI uses _LANG_ALIASES: zh-hans -> zh internally
# Our staged data uses language codes from HuggingFace (zh-hans for Chinese)
# The GitHub repo uses zh for Chinese

tagged = defaultdict(list)
unmatched = 0
matched = 0

for row in ds:
    lang = row["language"]
    rel = row["relation"]
    tmpl = row["template"]
    norm = normalize(tmpl)

    key = (lang, rel, norm)
    mt = tmpl_to_mt.get(key)

    # For English, templates are original ParaRel (not translated)
    # They won't match any MT system - assign all MT systems
    if lang == "en":
        for mt_name in MT_SHORT.values():
            tagged[mt_name].append(dict(row))
        matched += 1
        continue

    if mt is None:
        unmatched += 1
        continue

    tagged[mt].append(dict(row))
    matched += 1

print(f"  matched: {matched}, unmatched: {unmatched}")
for mt_name in sorted(tagged):
    n = len(tagged[mt_name])
    langs_in = set(r["language"] for r in tagged[mt_name])
    print(f"  {mt_name}: {n} rows, langs: {sorted(langs_in)}")

# Step 3: Save each as a separate Arrow dataset
for mt_name, rows in tagged.items():
    if not rows:
        continue
    out_dir = f"baselines/LSI/data/mpararel_{mt_name}"
    ds_mt = Dataset.from_list(rows)
    ds_mt.save_to_disk(out_dir)
    print(f"  saved {out_dir} ({len(ds_mt)} rows)")

print("Done!")
