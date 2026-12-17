"""Qwen visual SDPA with the released independent sequence boundaries.

The packed reference creates an N-by-N block mask and uses 3-D Q/K/V, which
forces quadratic math attention on CUDA. Batch equal-length windows/images
as independent 4-D SDPA sequences instead; keep all patches and RoPE values.
"""
from collections import defaultdict
from types import MethodType

import torch
from torch.nn import functional as F


def packed_sdpa(q,k,v,cu_seqlens):
    lengths=(cu_seqlens[1:]-cu_seqlens[:-1]).tolist()
    pieces=[tensor.split(lengths,dim=0) for tensor in (q,k,v)]
    groups=defaultdict(list)
    for i,length in enumerate(lengths):groups[length].append(i)
    outputs=[None]*len(lengths)
    for indices in groups.values():
        query,key,value=[torch.stack([parts[i].transpose(0,1) for i in indices])for parts in pieces]
        attended=F.scaled_dot_product_attention(query,key,value,dropout_p=0.)
        for i,part in zip(indices,attended.unbind(0)):outputs[i]=part.transpose(0,1)
    return torch.cat(outputs,dim=0)


def install(visual,apply_rotary):
    def forward(self,hidden_states,cu_seqlens,rotary_pos_emb=None,position_embeddings=None):
        n=hidden_states.shape[0]
        q,k,v=self.qkv(hidden_states).reshape(n,3,self.num_heads,-1).permute(1,0,2,3).unbind(0)
        if position_embeddings is None:
            emb=torch.cat((rotary_pos_emb,rotary_pos_emb),dim=-1)
            cos,sin=emb.cos(),emb.sin()
        else:cos,sin=position_embeddings
        q,k=apply_rotary(q,k,cos,sin)
        return self.proj(packed_sdpa(q,k,v,cu_seqlens).reshape(n,-1))
    count=0
    for layer in visual.modules():
        if type(layer).__name__=='Qwen2_5_VLVisionSdpaAttention':
            layer.forward=MethodType(forward,layer);count+=1
    if not count:raise ValueError('Expected released Qwen visual SDPA layers')
    return count


class CompactKVCache:
    """Keep the native start/recent frames, releasing old layers as we compact.

    The upstream list comprehension retains a complete old cache while building
    another complete cache. The aggregator owns this mutable list already; update
    each entry so its old storage can be freed before processing the next layer.
    """
    def __init__(self,reference):
        for key in ('start_size','recent_size','cache_size','k_seq_dim','v_seq_dim'):
            setattr(self,key,getattr(reference,key))

    def __call__(self,past_key_values):
        if past_key_values is None:return None
        length=past_key_values[0][0].size(self.k_seq_dim)
        if length<=self.cache_size:return past_key_values
        for i in range(len(past_key_values)):
            # Replace K before V as well, bounding temporary storage to one
            # tensor instead of a second full 24-layer VGGT cache.
            for index,dim in ((0,self.k_seq_dim),(1,self.v_seq_dim)):
                old=past_key_values[i][index]
                new=torch.cat((old.narrow(dim,0,self.start_size),
                    old.narrow(dim,length-self.recent_size,self.recent_size)),dim=dim)
                pair=list(past_key_values[i]);pair[index]=new
                past_key_values[i]=pair
                del old,new,pair
        return past_key_values


def install_chunked_rope(aggregator, *, max_tokens=4096):
    """Bound VGGT RoPE temporaries while preserving every cached token.

    The released RoPE is pointwise in token positions. Its full-history K
    tensor need not create full-history rotation/multiply/cat temporaries.
    Keep the original function, dtype, frequencies and separate output storage;
    in-place rotation would corrupt the unrotated keys retained in the cache.
    """
    if type(max_tokens) is not int or max_tokens<1:
        raise ValueError('RoPE max_tokens must be a positive integer; keep a bounded inference chunk size')
    rope=aggregator.rope
    if type(rope).__name__!='RotaryPositionEmbedding2D':
        raise ValueError('Expected the released VGGT RotaryPositionEmbedding2D; verify Janus model architecture')
    original=rope.forward

    def forward(self,tokens,positions):
        if tokens.shape[-2]<=max_tokens:return original(tokens,positions)
        if positions.ndim!=3 or positions.shape[1]!=tokens.shape[-2] or positions.shape[-1]!=2:
            raise ValueError('VGGT RoPE positions must match the complete token sequence; preserve cached frame geometry')
        output=torch.empty_like(tokens)
        for start in range(0,tokens.shape[-2],max_tokens):
            end=min(start+max_tokens,tokens.shape[-2])
            output[...,start:end,:]=original(tokens[...,start:end,:],positions[:,start:end,:])
        return output

    rope.forward=MethodType(forward,rope)
    return dict(max_tokens=max_tokens,cache_frames='unchanged',input_mutation=False)


def install_cache_offload(aggregator, *, layers=8):
    """Keep selected VGGT KV layers on CPU between calls, without truncation.

    Only storage placement changes. Restore the original dtype/device before
    the released attention call and leave its returned features on the GPU.
    """
    blocks=aggregator.global_blocks
    if type(layers) is not int or not 1<=layers<=len(blocks):
        raise ValueError('KV offload layers must be in [1, number of VGGT global blocks]; preserve the native cache length')

    def wrap(attention):
        original=attention.forward
        def forward(self,x,pos=None,attn_mask=None,past_key_values=None,use_cache=False):
            cached=past_key_values
            if use_cache and cached is not None:
                cached=tuple(tensor.to(x.device) for tensor in cached)
            result=original(x,pos=pos,attn_mask=attn_mask,past_key_values=cached,use_cache=use_cache)
            if not use_cache:return result
            features,kv=result
            return features,tuple(tensor.to('cpu') for tensor in kv)
        attention.forward=MethodType(forward,attention)

    for block in blocks[-layers:]:wrap(block.attn)
    return dict(offloaded_layers=layers,total_layers=len(blocks),cache_frames='unchanged',cache_dtype='unchanged')
