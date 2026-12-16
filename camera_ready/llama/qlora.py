"""Token-selective posterior QLoRA over an immutable NF4 backbone.

LoRA is active only at C/D, after the graph insertion. Evidence-prefix outputs
and all evidence KV caches remain independent of LoRA weights, exactly. This
is deliberately recorded as tail-only QLoRA, not full-sequence fine-tuning.
"""
from contextlib import contextmanager
import math,torch
from torch import nn

class TailLoRALinear(nn.Module):
 def __init__(self,base,rank,alpha):
  super().__init__();self.base=base;self.rank=rank;self.scale=alpha/rank;self.active_from=None
  self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32));self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
  nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
  for p in base.parameters():p.requires_grad_(False)
 @property
 def weight(self):return self.base.weight
 def forward(self,x):
  out=self.base(x)
  if self.active_from is not None:
   active = self.active_from
   if isinstance(active, tuple):
    indices = torch.tensor(active, device=x.device, dtype=torch.long)
    selected = x.index_select(-2, indices).float()
    delta = nn.functional.linear(nn.functional.linear(selected, self.lora_A), self.lora_B) * self.scale
    out = out.index_add(-2, indices, delta.to(out.dtype))
   else:
    tail = x[..., active:, :].float()
    delta = nn.functional.linear(nn.functional.linear(tail, self.lora_A), self.lora_B) * self.scale
    out = torch.cat((out[..., :active, :], out[..., active:, :] + delta.to(out.dtype)), dim=-2)
  return out

class TailQLoRA(nn.Module):
 def __init__(self,language,insert,rank=8,alpha=16):
  super().__init__();self.adapters=nn.ModuleDict();self.rank=rank;self.alpha=alpha
  for i in range(insert,len(language.layers)):
   layer=language.layers[i]
   # Self-attention only: visual cross-KVs stay immutable and hash-cacheable.
   if not hasattr(layer,'self_attn'):continue
   for name in ('q_proj','v_proj'):
    wrapped=TailLoRALinear(getattr(layer.self_attn,name),rank,alpha);setattr(layer.self_attn,name,wrapped);self.adapters[f'layer_{i}_{name}']=wrapped
 def trainable(self):return [(k,p) for k,p in self.named_parameters() if 'lora_' in k]
 def reset(self):
  for m in self.adapters.values():nn.init.kaiming_uniform_(m.lora_A,a=math.sqrt(5));nn.init.zeros_(m.lora_B);m.lora_A.grad=None;m.lora_B.grad=None;m.active_from=None
 @contextmanager
 def activate(self,start):
  previous=[m.active_from for m in self.adapters.values()]
  for m in self.adapters.values():m.active_from=start
  try:yield
  finally:
   for m,old in zip(self.adapters.values(),previous):m.active_from=old
 def parameters_only(self):return nn.ParameterDict({k.replace('.','__'):p for k,p in self.trainable()})
