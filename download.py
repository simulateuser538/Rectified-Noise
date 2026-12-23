import argparse
import hashlib
import json
import os
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download


REPO_ID = "xiangzai/recitified_noise"
CONFIGS = json.loads(Path(__file__).with_name("configs.json").read_text())


def dataset_name(name):
    return name.lower().replace("-", "").replace("_", "")


def add_weight_args(parser):
    parser.add_argument("--dataset", type=dataset_name, choices=CONFIGS)
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--repo-id", default=os.getenv("RN_REPO_ID", REPO_ID))
    parser.add_argument("--revision", default=os.getenv("RN_REVISION", "main"))
    parser.add_argument("--offline", action="store_true")


def resolve_weight(args, head=False):
    config = CONFIGS[args.dataset]
    name = f"depth_{args.depth}.pt" if head else config["backbone"]
    relative = f"{args.dataset}/{name}"
    path = args.weights_dir / relative
    target = path
    if not path.is_file():
        repo, filename, revision = args.repo_id, relative, args.revision
        if repo == REPO_ID:
            filename = f"recitified_noise/{args.dataset}_{name}" if head else config["source"][1]
        elif not head and args.dataset != "afhq":
            repo, filename = config["source"]
            revision = "main"
        path = Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                                   local_files_only=args.offline))
    expected = config["sha256"].get(name)
    if expected:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Check the dataset, depth and revision.")
    if path != target:
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            copy = Path(tmp) / name
            shutil.copyfile(path, copy)
            copy.replace(target)
    return str(target)


def find_model(model_name):
    path = Path(model_name)
    if not path.is_file() and str(model_name) == "SiT-XL-2-256x256.pt":
        path = Path("pretrained_models") / model_name
        if not path.is_file():
            repo, name = CONFIGS["imagenet"]["source"]
            path = Path(hf_hub_download(repo_id=repo, filename=name))
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint.get("ema", checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_weight_args(parser)
    parser.add_argument("--depth", type=int, choices=[0, 1, 2], default=1)
    parser.add_argument("--only", choices=["head", "backbone", "both"], default="both")
    args = parser.parse_args()
    if not args.dataset:
        parser.error("--dataset is required")
    if args.only != "backbone":
        print("head", resolve_weight(args, head=True))
    if args.only != "head":
        print("backbone", resolve_weight(args))
