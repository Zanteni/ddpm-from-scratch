"""
Generate a grid of images from a trained checkpoint (EMA weights by default).

    python scripts/sample.py --checkpoint outputs/celeba64/checkpoints/final.pt --num-images 64
"""

import argparse
import math

import torch
import torchvision

from ddpm.inference import generate, load_pretrained
from ddpm.utils import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-images", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", default="samples.png")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-ema", action="store_true", help="use raw weights instead of the EMA")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = load_pretrained(args.checkpoint, device, use_ema=not args.no_ema)

    images = torch.cat(list(generate(p.model, p.diffusion, p.config, args.num_images, args.batch_size)))
    torchvision.utils.save_image(images, args.output, nrow=int(math.sqrt(args.num_images)))
    print(f"Saved {args.num_images} samples to {args.output}")


if __name__ == "__main__":
    main()
