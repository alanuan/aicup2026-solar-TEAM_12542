"""Offline PEFT and numerical adapter checks. Never loads base weights or decodes images."""
import sys,hashlib,os,json,math,gc
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import torch,peft,transformers,safetensors
from safetensors.torch import load_file
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, get_peft_model_state_dict
from transformers import Qwen2_5_VLConfig,Qwen2_5_VLForConditionalGeneration
torch.set_num_threads(3)
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(4194304),b''):h.update(buf)
        return h.hexdigest()
@torch.no_grad()
def check(folder):
    config=LoraConfig.from_pretrained(str(folder),local_files_only=True)
    assert config.r==16 and config.lora_alpha==32 and config.bias=='none' and config.task_type=='CAUSAL_LM'
    assert config.base_model_name_or_path=='Qwen/Qwen2.5-VL-7B-Instruct'
    # Only the projection dimensions and names are needed for this test.
    conf=Qwen2_5_VLConfig(text_config=dict(hidden_size=3584,intermediate_size=18944,
        num_hidden_layers=28,num_attention_heads=28,num_key_value_heads=4))
    with torch.device('meta'):
        ref=Qwen2_5_VLForConditionalGeneration(conf)
        ref.name_or_path=config.base_model_name_or_path
        model=get_peft_model(ref,config,low_cpu_mem_usage=True)
    # PEFT places each adapter on its base linear layer's device. Shape-only
    # CPU views keep the real adapter on CPU without allocating a 7B checkpoint.
    for mod in model.modules():
        if not hasattr(mod,'lora_A') or 'default' not in mod.lora_A:continue
        layer=mod.get_base_layer()
        layer.weight=torch.nn.Parameter(torch.zeros(1,dtype=layer.weight.dtype).expand(layer.weight.shape),requires_grad=False)
    weights=folder/'adapter_model.safetensors'
    sd=load_file(str(weights),device='cpu')
    assert len(sd)==392
    out=set_peft_model_state_dict(model,sd,low_cpu_mem_usage=True)
    assert not out.unexpected_keys, out.unexpected_keys[:3]
    assert not any('lora_' in k for k in out.missing_keys)
    loaded=get_peft_model_state_dict(model,save_embedding_layers=False)
    assert set(sd)==set(loaded)
    for k,v in sd.items():
        assert v.device.type==loaded[k].device.type=='cpu'
        assert torch.equal(v,loaded[k]) and torch.isfinite(v).all() and torch.count_nonzero(v)>0,k
    g=torch.Generator().manual_seed(12542)
    layer_count=0
    model.eval()
    for key,mod in model.named_modules():
        if not hasattr(mod,'lora_A') or 'default' not in mod.lora_A:continue
        assert 'language_model' in key
        a,b=mod.lora_A['default'],mod.lora_B['default']
        assert a.in_features==mod.in_features and b.out_features==mod.out_features
        assert a.out_features==b.in_features==16
        inp=torch.randn(2,a.in_features,generator=g,dtype=a.weight.dtype)
        branch=b(a(inp))*mod.scaling['default']
        # Check both legs of the real adapter projection against the source matrices.
        expected=((inp@sd[key+'.lora_A.weight'].T)@sd[key+'.lora_B.weight'].T)*2.0
        torch.testing.assert_close(branch,expected,rtol=5e-5,atol=3e-6)
        assert torch.isfinite(branch).all() and branch.abs().max()>0
        layer_count+=1
    assert layer_count==196
    return dict(sha256=sha(weights),loaded_and_compared=len(loaded),
       tested_nonzero_lora_projections=layer_count,parameters=sum(v.numel() for v in sd.values()))
if __name__=='__main__':
    src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'original/aicup/model_v3/vlm_results/results'
    names=sys.argv[2:] or ('lora_foldA','lora_foldB','lora_full')
    results={}
    for name in names:
        results[name]=check(src/name);gc.collect()
        print('Checked',name,results[name]['sha256'],file=sys.stderr)
    assert len(set(v['sha256'] for v in results.values()))==len(names)
    print(json.dumps(dict(torch=torch.__version__,peft=peft.__version__,transformers=transformers.__version__,
         safetensors=safetensors.__version__,scope='All LoRA tensors and low-rank projection branches on CPU. Base model shape only (meta and zero-stride CPU views). No full Qwen forward pass.',adapters=results),indent=2))

