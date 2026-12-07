"""Run the Morphi training entry point with read-only instrumentation on one optimizer step."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch
from lerobot.scripts import lerobot_train as trainer
from prepare_train import prepare
from run_train import pretrained_construction
from safetensors import safe_open

def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    output=args.output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    checkpoint=args.checkpoint.resolve()
    assert not output.exists(), "Choose a new output directory for each run"
    with tempfile.TemporaryDirectory(prefix="omp-pi05-") as temp:
        tmp=Path(temp)
        config=prepare(root,checkpoint,output,tmp)
        cfg_path=tmp/"train.json"
        cfg_path.write_text(json.dumps(config))
        original=trainer.update_policy
        report={"trainer":str(Path(trainer.__file__).resolve()),"trainer_sha256":hashlib.sha256(Path(trainer.__file__).read_bytes()).hexdigest(),"checkpoint":str(checkpoint),"torch":torch.__version__,"device":torch.cuda.get_device_name(),"train_expert_only":True}
        def audited(metrics,policy,batch,optimizer,*args,**kwargs):
            name,param=next((n,t) for n,t in policy.named_parameters() if n.endswith("action_out_proj.weight"))
            before=param.detach().clone()
            with safe_open(str(checkpoint/"model.safetensors"),framework="pt",device="cpu") as f:
                key=next(k for k in f.keys() if k.endswith("action_out_proj.weight"))
                base=f.get_tensor(key).to(before.dtype)
            assert digest(base)==digest(before), "Projection differs from the pretrained checkpoint"
            report["checkpoint_projection_sha256"]=digest(base)
            report["parameter"]=name
            report["camera_batch"]={k:list(v.shape) for k,v in batch.items() if k.startswith("observation.images.")}
            report["action_shape"]=list(batch["action"].shape)
            assert report["action_shape"]==[1,50,23] and len(report["camera_batch"])==3
            report["initial_lr"]=optimizer.param_groups[0]["lr"]
            report["before_sha256"]=digest(before)
            def observe_grad(g):
                report["projection_gradient_l2"]=g.detach().float().norm().item()
            hook=param.register_hook(observe_grad)
            prepare=policy._preprocess_images
            def inspect_images(*image_args,**image_kwargs):
                prepared=prepare(*image_args,**image_kwargs)
                report["vision_input_shapes"]=[list(im.shape) for im in prepared[0]]
                report["vision_input_masks"]=[m.detach().cpu().tolist() for m in prepared[1]]
                assert len(prepared[0])==3 and all(bool(m.all()) for m in prepared[1])
                return prepared
            policy._preprocess_images=inspect_images
            try:
                result=original(metrics,policy,batch,optimizer,*args,**kwargs)
            finally:
                hook.remove()
                policy._preprocess_images=prepare
            delta=param.detach().float()-before.float()
            report.update(after_sha256=digest(param),changed_elements=(delta!=0).sum().item(),
                          parameter_elements=param.numel(),max_abs_delta=delta.abs().max().item(),
                          loss=float(metrics.loss.val),gradient_norm=float(metrics.grad_norm.val))
            assert report["changed_elements"]>0 and report["projection_gradient_l2"]>0 and torch.isfinite(delta).all()
            assert all(torch.isfinite(torch.tensor(report[k])) for k in ["loss","gradient_norm","projection_gradient_l2"])
            return result
        trainer.update_policy=audited
        sys.argv=["lerobot-train","--config_path="+str(cfg_path)]
        try:
            with pretrained_construction():
                trainer.main()
        finally:
            trainer.update_policy=original
        assert "after_sha256" in report
        output.mkdir(parents=True,exist_ok=True)
        (output/"optimizer_step.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
