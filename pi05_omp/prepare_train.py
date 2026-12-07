"""Materialize a relocatable Morphi LeRobot training configuration with checkpoint saving."""
import argparse
import hashlib
import json
from pathlib import Path

def prepare(root,checkpoint,output,control):
    dataset=root/"dataset"
    cfg=json.loads((root/"train_template.json").read_text())
    assert (checkpoint/"model.safetensors").is_file(),checkpoint
    for file,expected in json.loads((root/"source_hashes.json").read_text()).items():
        assert hashlib.sha256((root/file).read_bytes()).hexdigest()==expected,file
    stats=dataset/"meta/chunk_reference.json"
    meta=json.loads(stats.with_suffix(".metadata.json").read_text())
    meta["dataset_root"]=str(dataset)
    control.mkdir(parents=True,exist_ok=True)
    (control/"chunk_reference.json").write_bytes(stats.read_bytes())
    (control/"chunk_reference.metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    cfg["dataset"].update(root=str(dataset),chunk_reference_stats_path=str(control/"chunk_reference.json"))
    cfg["policy"]["pretrained_path"]=str(checkpoint)
    cfg["output_dir"]=str(output)
    return cfg

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True,help="New trainer output directory")
    p.add_argument("--config-dir",type=Path,required=True)
    p.add_argument("--steps",type=int,required=True)
    p.add_argument("--batch-size",type=int,default=1)
    args=p.parse_args()
    if args.steps<1 or args.batch_size<1:p.error("steps and batch size must be positive")
    cfg=prepare(Path(__file__).resolve().parent,args.checkpoint.resolve(),args.output.resolve(),args.config_dir.resolve())
    cfg.update(steps=args.steps,batch_size=args.batch_size,job_name="omp_pi05",save_checkpoint=True,save_freq=args.steps)
    path=args.config_dir/"train.json"
    path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n")
    print(path.resolve())
