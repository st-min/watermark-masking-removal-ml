import cv2 as cv
import numpy as np
import os
import random

import argparse

parser = argparse.ArgumentParser(description="Add randomized text watermarks to clean images.")
parser.add_argument("--input-dir", default="data/samples/original", help="Input clean image directory")
parser.add_argument("--output-dir", default="outputs/generated/watermarked_only", help="Output watermarked directory")
parser.add_argument("--text-file", default="data/watermark_texts.txt", help="Watermark text list file")
args = parser.parse_args()

# 입력 및 출력 디렉토리 경로
input_directory = args.input_dir
output_directory = args.output_dir
text_file_path = args.text_file

# 출력 디렉토리가 존재하지 않으면 생성
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

# 텍스트 파일에서 모든 워터마크 텍스트 읽기
with open(text_file_path, "r") as file:
    watermark_texts = file.readlines()

# 텍스트에서 공백 제거
watermark_texts = [text.strip() for text in watermark_texts if text.strip()]

def add_text_watermark(img, text, position, font_scale, color, thickness, alpha):
    # 워터마크용 투명 레이어 생성*
    overlay = img.copy()
    # 워터마크 텍스트 추가
    cv.putText(overlay, text, position, cv.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv.LINE_AA)
    # 투명도를 적용하여 원본 이미지와 오버레이 결합
    watermarked_img = cv.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    return watermarked_img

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

        # 워터마크가 들어갈 최소 크기 조건 확인
        if width < 100 or height < 100:
            print(f"Image too small for watermark: {image_path} (width: {width}, height: {height})")
            continue

        # 랜덤 워터마크 텍스트 선택
        watermark_text = random.choice(watermark_texts)

        # 랜덤 위치 설정
        x_position = random.randint(0, width - 100)
        y_position = random.randint(50, height - 50)
        position = (x_position, y_position)

        # 랜덤 글꼴 크기 설정
        font_scale = random.uniform(0.5, 2.0)

        # 랜덤 색상 설정 (RGB)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

        # 랜덤 두께 설정
        thickness = random.randint(1, 3)

        # 랜덤 투명도 설정
        alpha = random.uniform(0.3, 0.7)

        # 텍스트 워터마크 추가
        img_with_watermark = add_text_watermark(img, watermark_text, position, font_scale, color, thickness, alpha)

        # 변경된 이미지 저장
        output_path = os.path.join(output_directory, "watermarked_" + filename)
        cv.imwrite(output_path, img_with_watermark)
