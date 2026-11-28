import argparse
import os
import sys
from pathlib import Path

# Resolve third-party MIT DIP baseline (braindotai/Watermark-Removal-Pytorch)
REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY_DIR = REPO_ROOT / "third_party" / "watermark_removal_pytorch"
sys.path.insert(0, str(THIRD_PARTY_DIR))


def main():
    parser = argparse.ArgumentParser(description="Remove watermark using Deep Image Prior (PyTorch).")
    parser.add_argument(
        "--image-path",
        type=str,
        default="data/samples/watermarked/watermarked_000000000008.jpg",
        help="Path to the watermarked input image.",
    )
    parser.add_argument(
        "--mask-path",
        type=str,
        default="data/samples/masks/mask_000000000008.jpg",
        help="Path to the watermark mask image.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/dip_removed",
        help="Directory where the restored output image will be saved.",
    )
    parser.add_argument("--input-depth", type=int, default=32, help="Max channel dimension of the noise input.")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate.")
    parser.add_argument("--training-steps", type=int, default=2000, help="Number of DIP optimization iterations.")
    parser.add_argument("--show-step", type=int, default=200, help="Interval for visualizing intermediate results.")
    parser.add_argument("--reg-noise", type=float, default=0.05, help="Hyper-parameter for regularized noise input.")
    parser.add_argument("--max-dim", type=int, default=256, help="Max dimension of the final output image.")
    parser.add_argument("--no-show", action="store_true", help="Disable interactive matplotlib popups (headless mode).")
    args = parser.parse_args()

    if args.no_show:
        os.environ["MPLBACKEND"] = "Agg"

    import matplotlib.pyplot as plt
    if args.no_show:
        plt.show = lambda *a, **kw: plt.close("all")

    from api import remove_watermark

    image_abs = str(Path(args.image_path).resolve())
    mask_abs = str(Path(args.mask_path).resolve())
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_cwd = os.getcwd()
    try:
        os.chdir(out_dir)
        remove_watermark(
            image_path=image_abs,
            mask_path=mask_abs,
            max_dim=args.max_dim,
            reg_noise=args.reg_noise,
            input_depth=args.input_depth,
            lr=args.lr,
            show_step=max(1, args.show_step),
            training_steps=args.training_steps,
            tqdm_length=100,
        )
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    main()
