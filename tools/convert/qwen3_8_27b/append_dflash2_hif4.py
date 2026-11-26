#!/usr/bin/env python3
"""Append DFlash2 tensors to the existing custom HiF4+FP8(+MTP) artifact.

The base artifact is already packed; copying existing payload objects avoids needing the deleted BF16 base checkpoint.
"""
import json,sys,time
from pathlib import Path
import torch

from tools.artifact.container import Artifact, ArtifactWriter, ArtifactIdentity, TensorSpec, ResourceSpec, TensorObject, ResourceObject
from tools.artifact.layouts import encode_direct
from tools.convert.common.quantize import quantize_and_encode
from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_8_27b import dflash2_recipe
from tools.convert.qwen3_8_27b.dflash2_inventory import DFLASH2_TENSOR_SPECS

SRC=Path('/root/autodl-tmp/qwen38_hif4_fp8_mtp.ninfer')
DF=Path('/root/autodl-tmp/Qwen3.8-27B-DFlash2')
OUT=Path('/root/autodl-tmp/qwen38_hif4_fp8_mtp_dflash2.ninfer')

def cvt_spec(obj):
    if isinstance(obj,TensorObject):
        return TensorSpec(obj.name,obj.shape,obj.format,obj.layout)
    return ResourceSpec(obj.name,obj.encoding,obj.bytes)

def encode_dflash(t,fmt):
    if fmt=='BF16': return encode_direct(t.to(torch.bfloat16),'BF16')
    if fmt=='W8G32_F16S': return quantize_and_encode(t,'W8G32_F16S',device='cpu')
    raise ValueError(fmt)

def main():
    t0=time.time()
    cfg=json.loads((DF/'config.json').read_text())
    summary=dflash2_recipe.validate_config(cfg)
    print('dflash2 config valid:',summary['architecture'],summary['num_hidden_layers'],'layers',flush=True)
    art=Artifact.open(SRC)
    old_specs=[cvt_spec(o) for o in art.objects]
    old_names={o.name for o in art.objects}
    add_specs=[]
    for s in DFLASH2_TENSOR_SPECS:
        if s.name in old_names: raise RuntimeError('duplicate '+s.name)
        add_specs.append(TensorSpec(s.name,s.shape,s.format,s.layout))
    specs=old_specs+add_specs
    print('objects old',len(old_specs),'new_dflash2',len(add_specs),'total',len(specs),flush=True)
    if OUT.exists(): OUT.unlink()
    with ArtifactWriter(OUT,ArtifactIdentity('qwen3.8-27b','hif4-fp8'),specs) as w:
        for i,obj in enumerate(art.objects,1):
            w.write(obj.name,art.payload(obj))
            if i%100==0: print('copied',i,'/',len(art.objects),round(time.time()-t0,1),'s',flush=True)
        with ShardReader.from_file(DF/'model.safetensors') as reader:
            for i,s in enumerate(DFLASH2_TENSOR_SPECS,1):
                tensor=dflash2_recipe.materialize_tensor(s.name,reader)
                payload=encode_dflash(tensor,s.format)
                w.write(s.name,payload)
                print('dflash2',i,'/',len(DFLASH2_TENSOR_SPECS),s.name,round(time.time()-t0,1),'s',flush=True)
                del tensor,payload
    art.close()
    print('PACK_DONE',OUT,OUT.stat().st_size,'bytes',round(time.time()-t0,1),'s',flush=True)
if __name__=='__main__': main()
