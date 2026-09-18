#!/usr/bin/env python3
"""Make INCLINE's intervention.py runnable. The method is not changed.

Two defects stop the released code from executing at all:

  1. It hooks transformer.h.N.self_attention.att_out and .head_out. Neither exists in any
     public BLOOM implementation - att_out's equivalent is self_attention.dense, and
     head_out has no equivalent, so they ran against a locally modified modeling_bloom.py
     that was not released. att_out is remapped to dense; head_out is dropped.
  2. Both capture functions return seven values while all three call sites unpack five,
     which raises ValueError immediately. The returns are trimmed to the five the callers
     actually bind.

Neither change touches the intervention: every call site uses only mlp_val, the output of
transformer.h.N.mlp, which is captured exactly as before.
"""
import io

P = 'intervention_repro.py'
s = io.open(P, encoding='utf-8').read()

n_att = s.count('self_attention.att_out')
n_head = s.count('self_attention.head_out')
s = s.replace('self_attention.att_out', 'self_attention.dense')

# drop head_out from the traced set and from the returns
s = s.replace('    HEADS = [f"transformer.h.{i}.self_attention.head_out" for i in range(LAYERS)]\n',
              '    HEADS = []   # head_out does not exist in public BLOOM; unused downstream\n')
s = s.replace('ATT+MLP+MLP_up+MLP_down+ATT_post+EMB+QKV+HEADS+MLP_act',
              'ATT+MLP+MLP_up+MLP_down+ATT_post+EMB+QKV+MLP_act')
s = s.replace('        HEAD_value = [np.mean(ret[head_value].output.detach().cpu().numpy(),axis=1) for head_value in HEADS] \n', '')
s = s.replace('        HEAD_value = [ret[head_value].output[:,index,:].detach().cpu().numpy() for head_value in HEADS] \n', '')

n_ret = s.count('        return ATT_value, MLP_value,MLP_up_value,MLP_down_value,ATT_post_value,HEAD_value,MLP_act_value')
s = s.replace('        return ATT_value, MLP_value,MLP_up_value,MLP_down_value,ATT_post_value,HEAD_value,MLP_act_value',
              '        return ATT_value, MLP_value, MLP_up_value, MLP_down_value, ATT_post_value')

io.open(P, 'w', encoding='utf-8', newline='').write(s)
print(f'remapped {n_att} att_out -> dense | dropped {n_head} head_out | fixed {n_ret} returns')
import ast
ast.parse(s)
print('syntax OK')
