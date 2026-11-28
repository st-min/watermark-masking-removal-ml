import os
import random
from PIL import Image, ImageDraw, ImageFont

import argparse

parser = argparse.ArgumentParser(description="Generate 512x512 RGBA watermarked images and mask labels (Pillow).")
parser.add_argument("--input-dir", default="data/samples/original", help="Input clean image directory")
parser.add_argument("--output-dir", default="outputs/train_set/watermarked_images", help="Output watermarked directory")
parser.add_argument("--mask-dir", default="outputs/train_set/mask", help="Output mask directory")
parser.add_argument("--text-file", default="data/watermark_texts.txt", help="Watermark text list file")
args = parser.parse_args()

# 입력 디렉토리 경로 (원본 이미지 경로)
input_directory = args.input_dir
output_directory = args.output_dir
mask_directory = args.mask_dir
text_file_path = args.text_file

# 출력 디렉토리 생성
os.makedirs(output_directory, exist_ok=True)
os.makedirs(mask_directory, exist_ok=True)

# 텍스트 파일에서 워터마크 텍스트 읽기
with open(text_file_path, "r") as file:
    watermark_texts = file.readlines()
watermark_texts = [text.strip() for text in watermark_texts if text.strip()]

# 리사이즈 규격
TARGET_SIZE = (512, 512)

def preprocess_image(image_path):
    """이미지를 로드"""
    try:
        img = Image.open(image_path).convert("RGBA")  # RGBA로 변환
        return img
    except Exception as e:
        print(f"Error in loading image {image_path}: {e}")
        return None

def resize_image(img):
    """이미지를 리사이즈"""
    return img.resize(TARGET_SIZE)

def add_text_watermark_and_mask(img, text, font_size, color, alpha):
    """Pillow를 활용한 텍스트 워터마크 및 마스크 생성"""
    width, height = img.size
    font = None
    for candidate in (
        "arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            font = ImageFont.truetype(candidate, font_size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    # 텍스트 크기 계산
    bbox = font.getbbox(text)  # 텍스트 바운딩 박스 가져오기
    text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]

    # 워터마크 위치 설정
    x = random.randint(0, max(1, width - text_width))
    y = random.randint(0, max(1, height - text_height))

    # 워터마크 추가를 위한 이미지 및 마스크 레이어 생성
    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    mask = Image.new("L", img.size, 0)

    draw_overlay = ImageDraw.Draw(overlay)
    draw_mask = ImageDraw.Draw(mask)

    # 텍스트 추가 (워터마크 레이어와 마스크)
    draw_overlay.text((x, y), text, font=font, fill=(*color, int(255 * alpha)))
    draw_mask.text((x, y), text, font=font, fill=255)

    # 워터마크와 원본 이미지 합성
    watermarked_img = Image.alpha_composite(img, overlay)
    return watermarked_img.convert("RGBA"), mask

# 워터마크 추가 및 마스크 저장
file_list = [file_name for file_name in os.listdir(input_directory) if
             file_name.lower().endswith(('.png', '.jpg', '.jpeg'))]
total_files = len(file_list)
processed_count = 0
skipped_count = 0
verification_success_count = 0
verification_failure_count = 0

for index, file_name in enumerate(file_list):
    file_path = os.path.join(input_directory, file_name)

    try:
        # 이미지 로드
        img = preprocess_image(file_path)
        if img is None:
            skipped_count += 1
            continue

        # 랜덤 워터마크 텍스트 선택 및 속성 설정
        watermark_text = random.choice(watermark_texts)

        ## 지정된 워터마크 텍스트 파일의 텍스트들 중 1택

        font_size = random.randint(TARGET_SIZE[0] // 16, TARGET_SIZE[0] // 8)
        color = [255, 255, 255] if random.random() > 0.5 else [random.randint(0, 255) for _ in range(3)]
        alpha = random.uniform(0.5, 0.7)

        # 워터마크 생성
        watermarked_img, mask = add_text_watermark_and_mask(img, watermark_text, font_size, color, alpha)

        # 리사이즈
        watermarked_img = resize_image(watermarked_img)
        mask = resize_image(mask)

        # 워터마크 이미지 저장
        watermarked_img.convert("RGB").save(os.path.join(output_directory, file_name))

        # 마스크 이미지 저장 (PNG 형식으로 저장)
        mask_filename = os.path.splitext(file_name)[0] + '.png'
        mask.save(os.path.join(mask_directory, mask_filename))

        processed_count += 1

    except Exception as e:
        print(f"Skipping {file_name}: {e}")
        skipped_count += 1
        continue

print(f"\nProcessing Complete!")
print(f"Successfully processed: {processed_count} images")
print(f"Skipped due to errors: {skipped_count} images")
