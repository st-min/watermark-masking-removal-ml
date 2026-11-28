import cv2 as cv
import numpy as np
import os
import random

import argparse

parser = argparse.ArgumentParser(description="Generate synthetic watermarked images and binary masks (OpenCV).")
parser.add_argument("--input-dir", default="data/samples/original", help="Input clean image directory")
parser.add_argument("--output-dir", default="outputs/generated/watermarked", help="Output watermarked image directory")
parser.add_argument("--mask-dir", default="outputs/generated/masks", help="Output binary mask directory")
parser.add_argument("--text-file", default="data/watermark_texts.txt", help="Watermark text list file")
args = parser.parse_args()

# 입력 및 출력 디렉토리 경로
input_directory = args.input_dir
output_directory = args.output_dir
mask_directory = args.mask_dir
text_file_path = args.text_file

# 출력 디렉토리가 존재하지 않으면 생성
if not os.path.exists(output_directory):
    os.makedirs(output_directory)
if not os.path.exists(mask_directory):
    os.makedirs(mask_directory)

# 텍스트 파일에서 모든 워터마크 텍스트 읽기
with open(text_file_path, "r") as file:
    watermark_texts = file.readlines()

# 텍스트에서 공백 제거
watermark_texts = [text.strip() for text in watermark_texts if text.strip()]

def add_text_watermark(img, text, position, font_scale, color, thickness, alpha):
    # 워터마크용 투명 레이어 생성
    overlay = img.copy()
    # 워터마크 텍스트 추가
    cv.putText(overlay, text, position, cv.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv.LINE_AA)
    # 투명도를 적용하여 원본 이미지와 오버레이 결합
    watermarked_img = cv.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    return watermarked_img

def create_watermark_mask(img, position, text, font_scale, thickness):
    # 마스크용 빈 이미지 생성 (검은색 배경)
    # mask = np.zeros_like(img, dtype=np.uint8)
    mask = np.ones_like(img, dtype=np.uint8) * 255
    # 워터마크 위치에 흰색 텍스트 추가
    cv.putText(mask, text, position, cv.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv.LINE_AA)
    # 그레이스케일 마스크 생성
    grayscale_mask = cv.cvtColor(mask, cv.COLOR_BGR2GRAY)
    return grayscale_mask

# 디렉토리 내의 모든 파일에 대해 작업을 수행
for filename in os.listdir(input_directory):
    if filename.endswith(".jpg") or filename.endswith(".png"):  # 이미지 파일에 대해서만 작업
        # 이미지 경로 설정
        image_path = os.path.join(input_directory, filename)
        # 이미지 열기
        img = cv.imread(image_path)
        # 에러 처리
        if img is None:
            print(f"Failed to load image: {image_path}")
            continue

        # 이미지 크기 가져오기
        height, width = img.shape[:2]

        # 랜덤 워터마크 텍스트 선택
        watermark_text = random.choice(watermark_texts)

        # 랜덤 위치 설정
        x_position = random.randint(0, width - 100)
        y_position = random.randint(50, height - 50)
        position = (x_position, y_position)

        # 랜덤 글꼴 크기 설정
        font_scale = random.uniform(0.5, 2.0)

        # 랜덤 색상 설정 (RGB)
        color = (random.randint(0, 0), random.randint(0, 0), random.randint(0, 0))

        # 랜덤 두께 설정
        thickness = random.randint(1, 3)

        # 랜덤 투명도 설정
        alpha = random.uniform(0.9, 1.0)

        # 텍스트 워터마크 추가
        img_with_watermark = add_text_watermark(img, watermark_text, position, font_scale, color, thickness, alpha)

        # 워터마크 마스크 생성
        watermark_mask = create_watermark_mask(img, position, watermark_text, font_scale, thickness)

        # 변경된 이미지 저장
        output_path = os.path.join(output_directory, "watermarked_" + filename)
        cv.imwrite(output_path, img_with_watermark)

        # 워터마크 마스크 저장
        mask_path = os.path.join(mask_directory, "mask_" + filename)
        cv.imwrite(mask_path, watermark_mask)
