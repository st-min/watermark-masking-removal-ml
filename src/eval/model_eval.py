import argparse
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def calculate_psnr(original_img, removed_image):
    """Calculate the Peak Signal-to-Noise Ratio (PSNR) between two images."""
    mse = np.mean((original_img.astype(np.float64) - removed_image.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    max_pixel = 255.0
    return float(20 * np.log10(max_pixel / np.sqrt(mse)))


def calculate_ssim(original_img, removed_image):
    """Calculate the Structural Similarity Index Measure (SSIM) between two images."""
    data_range = float(removed_image.max() - removed_image.min()) or 255.0
    channel_axis = -1 if original_img.ndim == 3 else None
    return float(ssim(original_img, removed_image, data_range=data_range, channel_axis=channel_axis))


def resize_images_to_match(original_img, removed_image):
    """Resize original_img to match the dimensions of removed_image."""
    height, width = removed_image.shape[:2]
    original_img_resized = cv2.resize(original_img, (width, height), interpolation=cv2.INTER_AREA)
    return original_img_resized, removed_image


def main():
    parser = argparse.ArgumentParser(description="Evaluate watermark removal quality using PSNR and SSIM.")
    parser.add_argument(
        "--original",
        default="data/samples/original/000000000008.jpg",
        help="Path to the clean original reference image.",
    )
    parser.add_argument(
        "--removed",
        default="docs/samples/watermarked_000000000008-output.jpg",
        help="Path to the watermark-removed output image.",
    )
    args = parser.parse_args()

    original_img = cv2.imread(args.original)
    removed_image = cv2.imread(args.removed)

    if original_img is None:
        raise FileNotFoundError(f"Original image not found at {args.original}")
    if removed_image is None:
        raise FileNotFoundError(f"Watermark removed image not found at {args.removed}")

    original_img, removed_image = resize_images_to_match(original_img, removed_image)

    original_img_gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    removed_image_gray = cv2.cvtColor(removed_image, cv2.COLOR_BGR2GRAY)

    psnr_value = calculate_psnr(original_img, removed_image)
    ssim_value = calculate_ssim(original_img_gray, removed_image_gray)
    print(f"Original : {args.original}")
    print(f"Removed  : {args.removed}")
    print(f"PSNR     : {psnr_value:.2f} dB")
    print(f"SSIM     : {ssim_value:.4f}")


if __name__ == "__main__":
    main()
