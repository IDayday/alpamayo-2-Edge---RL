"""Implicit Gaussian map. Counter depends only on parameter coordinate and output column."""
import math
import torch
import triton
import triton.language as tl

@triton.jit
def _normal(dst, count, seed, BLOCK:tl.constexpr):
    j=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.randn(seed,j)
    tl.store(dst+j,x,mask=j<count)

def project(flat):
    # One deterministic Philox substream per 131072 consecutive FP32 parameters.
    flat=flat.reshape(-1,flat.shape[-1])
    n=flat.shape[-1];chunk=131072
    out=flat.new_zeros(len(flat),512,dtype=torch.float32)
    scratch=torch.empty((chunk,512),device=flat.device,dtype=torch.float32)
    for i in range(0,n,chunk):
        size=min(n-i,chunk)
        _normal[(triton.cdiv(size*512,1024),)](scratch,size*512,241223+i//chunk,BLOCK=1024)
        out.addmm_(flat[:,i:i+size].float(),scratch[:size],alpha=1/math.sqrt(512))
    return out.detach().cpu()

def params(h):
    h.requires_grad_(False)
    h.expert.layers[-5:].requires_grad_(True)
    h.expert.norm.requires_grad_(True)
    h.action_out_proj.requires_grad_(True)
    return [p for p in h.parameters() if p.requires_grad]

def vector(obj,ps,retain_graph=False):
    return torch.cat([v.flatten().float() for v in torch.autograd.grad(obj,ps,retain_graph=retain_graph)])
