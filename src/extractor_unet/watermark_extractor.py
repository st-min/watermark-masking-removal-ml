import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from PIL import Image

# 1. 손실 함수 재정의
import tensorflow.keras.backend as K

def focal_loss(y_true, y_pred, gamma=2., alpha=0.25):
    y_true = K.flatten(y_true)
    y_pred = K.flatten(y_pred)
    BCE = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    BCE_exp = K.exp(-BCE)
    focal = alpha * (1 - BCE_exp) ** gamma * BCE
    return focal

def dice_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    return 1 - (2 * intersection + 1) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + 1)

def combined_loss(y_true, y_pred):
    """Dice Loss + Focal Loss"""
    dice = dice_loss(y_true, y_pred)
    focal = focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25)
    return 0.5 * dice + 0.5 * focal

# 2. 모델 로드 (custom_objects를 활용)
model_path = os.environ.get("WM_MODEL_PATH", "outputs/models/unet_model_512x512.keras")
try:
    model = load_model(model_path, compile=False, custom_objects={
        'combined_loss': combined_loss,
        'iou_metric': lambda y_true, y_pred: tf.keras.metrics.MeanIoU(num_classes=2)(y_true, y_pred),
        'f1_score_metric': lambda y_true, y_pred: 2 * (tf.reduce_sum(y_true * y_pred) /
                            (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + K.epsilon()))
    })
    print("Model loaded successfully with custom loss and metrics.")

    # 모델 재컴파일 (옵티마이저와 메트릭 설정)
    model.compile(
        optimizer='adam',  # 기존에 사용한 옵티마이저 설정
        loss=combined_loss,  # 손실 함수 재설정
        metrics=['accuracy']
    )
    print("Model recompiled successfully.")
except Exception as e:
    print("Error loading model.")
    raise e

# 3. 이미지 전처리 함수
def preprocess_image(image_path, target_size=(512, 512)):
    """이미지 전처리 (512x512으로 리사이즈 및 정규화)"""
    image = load_img(image_path, target_size=target_size)
    image = img_to_array(image) / 255.0
    return np.expand_dims(image, axis=0)

# 4. 마스크 후처리 함수
def postprocess_mask(mask, original_size):
    """예측된 마스크를 후처리하여 원본 크기로 변환"""
    mask = mask.squeeze()
    mask = 1 - mask  # 색상 반전
    mask = (mask * 255).astype(np.uint8)
    mask = Image.fromarray(mask).resize(original_size, Image.Resampling.LANCZOS)
    return mask

# 5. 마스크 예측 및 저장 함수
def predict_and_save_masks(image_dir, output_dir, target_size=(512, 512)):
    """입력 이미지에서 마스크를 예측하고 저장"""
    os.makedirs(output_dir, exist_ok=True)

    image_filenames = [fname for fname in os.listdir(image_dir) if fname.endswith(('.png', '.jpg', '.jpeg'))]
    for i, image_filename in enumerate(image_filenames):
        image_path = os.path.join(image_dir, image_filename)
        print(f"Processing {i + 1}/{len(image_filenames)}: {image_filename}")

        original_image = Image.open(image_path)
        original_size = original_image.size
        preprocessed_image = preprocess_image(image_path, target_size)
        predicted_mask = model.predict(preprocessed_image)[0]

        mask = postprocess_mask(predicted_mask, original_size)
        mask_output_path = os.path.join(output_dir, f"{os.path.splitext(image_filename)[0]}_mask.png")
        mask.save(mask_output_path, format="PNG")
        print(f"Saved mask: {mask_output_path}")

# 6. 경로 설정 및 함수 실행
input_image_dir = os.environ.get("WM_TEST_IMAGE_DIR", "data/samples/watermarked")
output_mask_dir = os.environ.get("WM_OUT_MASK_DIR", "outputs/predicted_masks")

predict_and_save_masks(input_image_dir, output_mask_dir)
print("All masks have been generated and saved.")
