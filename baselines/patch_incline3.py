#!/usr/bin/env python3
"""Restore float32, which is what INCLINE actually ran in.

Their loader passes torch_dtype=None. In the transformers version they used that meant
"load as float32"; modern transformers respects the checkpoint dtype, so bloomz-7b1-mt now
loads as float16. That breaks their alignment fit outright - numpy's lstsq rejects float16 -
and, more importantly, it would change the numerics of a least-squares solve on a
rank-deficient 500 x 4096 system even if it ran.

Loading in float32 reproduces their arithmetic. The model is 7B, so this costs about 28 GB
of VRAM instead of 14 GB, which the card has. The astype is belt and braces for the case
where a future default changes again.
"""
import io

P = 'intervention_repro.py'
s = io.open(P, encoding='utf-8').read()

a = """mt = ModelAndTokenizer(
    model_name,
)"""
b = """mt = ModelAndTokenizer(
    model_name,
    torch_dtype=torch.float32,   # their torch_dtype=None meant fp32 in older transformers
)"""
assert a in s, 'ModelAndTokenizer call not found'
s = s.replace(a, b, 1)

a = "transformation_matrix = np.linalg.lstsq(train_mlp_acts_zh[:,i,:], train_mlp_acts_en[:,i,:], rcond=None)[0]"
b = ("transformation_matrix = np.linalg.lstsq(train_mlp_acts_zh[:,i,:].astype(np.float32),\n"
     "                                                train_mlp_acts_en[:,i,:].astype(np.float32),\n"
     "                                                rcond=None)[0]")
assert a in s, 'lstsq call not found'
s = s.replace(a, b, 1)

io.open(P, 'w', encoding='utf-8', newline='').write(s)
import ast; ast.parse(s)
print('float32 restored, lstsq guarded, syntax OK')
