"""
Compute FID for a checkpoint and log it to Weights & Biases.

Generates --num-images samples, extracts InceptionV3 features for them and
for as many real training images, and reports the Frechet distance. Use the
same --num-images when comparing runs: FID is biased by sample count
(10k is a common budget; 50k is the paper standard).

    python scripts/evaluate.py --checkpoint outputs/celeba64/checkpoints/final.pt --num-images 10000
"""

import argparse
import itertools

import torch
import wandb
from tqdm import tqdm

from ddpm.datasets import DATASETS, unnormalize_to_zero_to_one
from ddpm.evaluation import compute_fid, get_inception_features, load_inception_model
from ddpm.inference import generate, load_pretrained
from ddpm.utils import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-images", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--data-root", help="override the dataset root stored in the checkpoint")
    parser.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = load_pretrained(args.checkpoint, device)
    cfg = p.config
    inception = load_inception_model(device)

    dataset = DATASETS.build(cfg.data.name, args.data_root or cfg.data.root, cfg.data.image_size)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                                         num_workers=cfg.data.num_workers)
    real = [get_inception_features(unnormalize_to_zero_to_one(x.to(device)), inception)
            for x in tqdm(itertools.islice(loader, -(-args.num_images // args.batch_size)), desc="real")]
    fake = [get_inception_features(x, inception)
            for x in tqdm(generate(p.model, p.diffusion, cfg, args.num_images, args.batch_size), desc="generated")]

    fid = compute_fid(torch.cat(real)[:args.num_images], torch.cat(fake))
    print(f"FID ({args.num_images} images): {fid:.2f}")

    run = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, job_type="eval",
                     mode=args.wandb_mode, config={**cfg.to_dict(), "eval": vars(args)})
    run.summary.update({"eval/fid": fid, "eval/num_images": args.num_images, "eval/checkpoint_step": p.step})
    run.finish()


if __name__ == "__main__":
    main()
