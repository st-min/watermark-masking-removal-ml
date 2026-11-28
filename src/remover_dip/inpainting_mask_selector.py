import cv2
import numpy as np

# 글로벌 변수
drawing = False  # 드래그 상태를 추적
start_point = None  # 드래그 시작 좌표
mask = None  # 마스크 이미지

def select_watermark(event, x, y, flags, param):
    global drawing, start_point, mask

    if event == cv2.EVENT_LBUTTONDOWN:  # 마우스 왼쪽 버튼 클릭 시작
        drawing = True
        start_point = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE:  # 마우스 이동
        if drawing:
            # 선택 영역을 실시간으로 보여주기 위해 이미지 복사본 갱신
            temp_image = image.copy()
            cv2.rectangle(temp_image, start_point, (x, y), (0, 255, 0), 2)
            cv2.imshow("Select Watermark", temp_image)

    elif event == cv2.EVENT_LBUTTONUP:  # 마우스 왼쪽 버튼 클릭 종료
        drawing = False
        end_point = (x, y)

        # 마스크에 선택된 영역 추가 (검정색으로 칠함)
        cv2.rectangle(mask, start_point, end_point, 0, -1)

        # 선택된 영역을 원본 이미지에 초록색으로 표시
        cv2.rectangle(image_copy, start_point, end_point, (0, 255, 0), 2)
        cv2.imshow("Select Watermark", image_copy)

# 워터마크가 포함된 이미지 경로
import argparse, os
parser = argparse.ArgumentParser(description="Interactive OpenCV drag-box watermark mask generator.")
parser.add_argument("--image", default="data/samples/watermarked/watermarked_000000000008.jpg", help="Input watermarked image")
parser.add_argument("--output-mask", default="outputs/manual_mask.jpg", help="Output mask image path")
args = parser.parse_args()
image_path = args.image
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError(f"Cannot read the image at {image_path}. Please check the file path.")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV는 기본적으로 BGR 형식

# 이미지 복사본 및 마스크 초기화
image_copy = image.copy()
mask = np.ones(image.shape[:2], dtype=np.uint8) * 255  # 기본적으로 흰색(255)으로 설정

# 창 생성 및 마우스 이벤트 등록
cv2.namedWindow("Select Watermark")
cv2.setMouseCallback("Select Watermark", select_watermark)

# 사용자가 선택 완료할 때까지 대기
cv2.imshow("Select Watermark", image_copy)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 마스크 저장
mask_path = args.output_mask
os.makedirs(os.path.dirname(mask_path) or ".", exist_ok=True)
cv2.imwrite(mask_path, mask)

# 결과 확인
cv2.imshow("Generated Mask", mask)
cv2.waitKey(0)
cv2.destroyAllWindows()

print(f"Mask saved to {mask_path}")