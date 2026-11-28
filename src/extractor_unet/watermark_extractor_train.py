import os
import numpy as np
import random
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import tensorflow.keras.backend as K
from tensorflow.keras.regularizers import l2

from tensorflow.keras.callbacks import ModelCheckpoint

# 1. 데이터 로드 및 tf.data API를 활용한 데이터 생성
def parse_function(image_filename, mask_filename, target_size=(512, 512)):
    """워터마크 제거를 위한 데이터 증강"""
    image = tf.io.read_file(image_filename)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, target_size) / 255.0  # 정규화

    mask = tf.io.read_file(mask_filename)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, target_size) / 255.0  # 정규화

    # 데이터 증강 선택
    aug_choice = random.randint(0, 9)

    if aug_choice == 0:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)
    elif aug_choice == 1:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)
    elif aug_choice == 2:
        image = tf.image.rot90(image)
        mask = tf.image.rot90(mask)
    elif aug_choice == 3:
        image = tf.image.random_brightness(image, max_delta=0.2)
    elif aug_choice == 4:
        image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    elif aug_choice == 5:
        scale = tf.random.uniform([], 0.9, 1.1)
        new_height = tf.cast(target_size[0] * scale, tf.int32)
        new_width = tf.cast(target_size[1] * scale, tf.int32)
        image = tf.image.resize_with_crop_or_pad(image, new_height, new_width)
        mask = tf.image.resize_with_crop_or_pad(mask, new_height, new_width)
        image = tf.image.resize(image, target_size)
        mask = tf.image.resize(mask, target_size)
    elif aug_choice == 6 and random.random() > 0.95:
        delta_hue = random.uniform(-0.05, 0.05)
        image = tf.image.adjust_hue(image, delta_hue)
        image = tf.image.adjust_saturation(image, random.uniform(0.9, 1.1))
    elif aug_choice == 7:
        kernel = tf.constant([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]], dtype=tf.float32)
        kernel = tf.expand_dims(kernel, axis=-1)  # [3, 3] -> [3, 3, 1]
        kernel = tf.tile(kernel, [1, 1, 3])  # [3, 3, 1] -> [3, 3, 3]
        kernel = tf.reshape(kernel, [3, 3, 3, 3])  # 필터를 각 채널에 적용: [3, 3, 3, 3]

        # 배치 차원 추가 후 Conv2D 필터 적용
        image = tf.nn.conv2d(tf.expand_dims(image, axis=0), kernel, strides=[1, 1, 1, 1], padding='SAME')

        # 배치 차원 제거 및 입력 이미지 형태 유지
        image = tf.squeeze(image, axis=0)  # [1, height, width, channels] -> [height, width, channels]

    elif aug_choice == 8:
        r_scale, g_scale, b_scale = tf.random.uniform([3], 0.9, 1.1)
        image = image * [r_scale, g_scale, b_scale]
        image = tf.clip_by_value(image, 0.0, 1.0)

    if random.random() > 0.5:  # 50% 확률로 배경 어둡게
        image = tf.image.adjust_brightness(image, delta=-0.3)

    if random.random() > 0.8:
        noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.015, dtype=tf.float32)
        image = tf.clip_by_value(image + noise, 0.0, 1.0)

    return image, mask

def create_tf_data_split(image_dir, mask_dir, batch_size, target_size=(512, 512), test_size=0.2):
    """이미지와 마스크 데이터를 TensorFlow Dataset으로 분할"""
    image_filenames = sorted([os.path.join(image_dir, fname) for fname in os.listdir(image_dir) if fname.endswith(('.png', '.jpg', '.jpeg'))])
    mask_filenames = sorted([os.path.join(mask_dir, fname) for fname in os.listdir(mask_dir) if fname.endswith('.png')])

    matched_images = []
    matched_masks = []

    for img_file in image_filenames:
        base_name = os.path.splitext(os.path.basename(img_file))[0]
        mask_file = os.path.join(mask_dir, f"{base_name}.png")
        if mask_file in mask_filenames:
            matched_images.append(img_file)
            matched_masks.append(mask_file)

    if len(matched_images) != len(matched_masks):
        raise ValueError(f"Mismatch in matched data: {len(matched_images)} images and {len(matched_masks)} masks")

    train_images, val_images, train_masks, val_masks = train_test_split(matched_images, matched_masks, test_size=test_size, random_state=42)

    train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_masks))
    train_dataset = train_dataset.map(lambda x, y: parse_function(x, y, target_size), num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset = train_dataset.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_dataset = tf.data.Dataset.from_tensor_slices((val_images, val_masks))
    val_dataset = val_dataset.map(lambda x, y: parse_function(x, y, target_size), num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_dataset, val_dataset

# 2. U-Net 모델 정의
from tensorflow.keras.regularizers import l2

# 2. U-Net 모델 정의 (L2 정규화 추가)
def unet_model(input_shape=(512, 512, 3), l2_lambda=1e-4):
    """Dropout과 Batch Normalization, L2 정규화를 적용한 U-Net 모델"""
    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(inputs)
    c1 = layers.BatchNormalization()(c1)
    c1 = layers.Activation('elu')(c1)
    c1 = layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(c1)  # Conv 추가
    c1 = layers.BatchNormalization()(c1)
    c1 = layers.Activation('elu')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    p1 = layers.Dropout(0.1)(p1)

    c2 = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(p1)
    c2 = layers.BatchNormalization()(c2)
    c2 = layers.Activation('elu')(c2)
    c2 = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(c2)  # Conv 추가
    c2 = layers.BatchNormalization()(c2)
    c2 = layers.Activation('elu')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    p2 = layers.Dropout(0.3)(p2)

    c3 = layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(p2)
    c3 = layers.BatchNormalization()(c3)
    c3 = layers.Activation('elu')(c3)
    c3 = layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(c3)  # Conv 추가
    c3 = layers.BatchNormalization()(c3)
    c3 = layers.Activation('elu')(c3)
    c3 = layers.Dropout(0.5)(c3)

    # Decoder
    u4 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c3)
    u4 = layers.concatenate([u4, c2])
    c4 = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(u4)
    c4 = layers.BatchNormalization()(c4)
    c4 = layers.Activation('elu')(c4)
    c4 = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(c4)  # Conv 추가
    c4 = layers.BatchNormalization()(c4)
    c4 = layers.Activation('elu')(c4)
    c4 = layers.Dropout(0.3)(c4)

    u5 = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c4)
    u5 = layers.concatenate([u5, c1])
    c5 = layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(u5)
    c5 = layers.BatchNormalization()(c5)
    c5 = layers.Activation('elu')(c5)
    c5 = layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2(l2_lambda))(c5)  # Conv 추가
    c5 = layers.BatchNormalization()(c5)
    c5 = layers.Activation('elu')(c5)
    c5 = layers.Dropout(0.2)(c5)

    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid', kernel_regularizer=l2(l2_lambda))(c5)

    model = models.Model(inputs=[inputs], outputs=[outputs])
    return model



# 3. IoU 및 F1 Score 계산 함수
def iou_metric(y_true, y_pred):
    """IoU (Intersection over Union) 계산"""
    y_true = tf.cast(y_true > 0.5, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true + y_pred) - intersection
    return intersection / (union + tf.keras.backend.epsilon())

def f1_score_metric(y_true, y_pred):
    """F1 Score 계산"""
    y_true = tf.cast(y_true > 0.5, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    tp = tf.reduce_sum(y_true * y_pred)
    precision = tp / (tf.reduce_sum(y_pred) + tf.keras.backend.epsilon())
    recall = tp / (tf.reduce_sum(y_true) + tf.keras.backend.epsilon())
    return 2 * (precision * recall) / (precision + recall + tf.keras.backend.epsilon())

# 4. 데이터 경로 및 설정
image_dir = os.environ.get("WM_IMAGE_DIR", "data/samples/watermarked")
mask_dir = os.environ.get("WM_MASK_DIR", "data/samples/masks")
model_dir = os.environ.get("WM_MODEL_DIR", "outputs/models")
os.makedirs(model_dir, exist_ok=True)
batch_size = 16
target_size = (512, 512)

train_val_ratio = 0.2  # Validation 데이터 비율 설정
train_dataset, val_dataset = create_tf_data_split(image_dir, mask_dir, batch_size, target_size, test_size=train_val_ratio)

# 5. U-Net 모델 생성
model = unet_model()

# 6. 학습률 스케줄링 및 모델 컴파일
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

# 손실 함수 개선: Dice Loss + Focal Loss 사용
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

model.compile(optimizer=optimizer,
              loss=combined_loss,
              metrics=['accuracy', iou_metric, f1_score_metric])

# 7. 조기 종료 콜백, 학습률 감소 콜백, 그리고 체크포인트 콜백 추가
checkpoint_callback = ModelCheckpoint(
    filepath=os.path.join(model_dir, 'unet_checkpoint.keras'),  # 저장 경로
    monitor='val_loss',  # val_loss 기준으로 가장 좋은 가중치 저장
    save_best_only=True,  # 가장 좋은 가중치만 저장
    save_weights_only=False,  # 전체 모델 저장 (True로 설정 시 가중치만 저장)
    verbose=1  # 저장 시 로그 출력
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=6,
    restore_best_weights=True
)

lr_callback = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-6
)

# 8. 모델 학습
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=30,
    callbacks=[early_stopping, lr_callback]
)


# 9. 모델 저장
model.save(os.path.join(model_dir, 'unet_model_512x512.keras'))
print("U-Net Model saved in Native Keras format.")

# 10. 학습 결과 시각화
def plot_history(history):
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    accuracy = history.history['accuracy']
    val_accuracy = history.history['val_accuracy']
    iou = history.history['iou_metric']
    val_iou = history.history['val_iou_metric']
    f1_score = history.history['f1_score_metric']
    val_f1_score = history.history['val_f1_score_metric']

    epochs = range(1, len(loss) + 1)

    plt.figure(figsize=(15, 10))

    # 손실 그래프
    plt.subplot(2, 2, 1)
    plt.plot(epochs, loss, 'b', label='Training Loss')
    plt.plot(epochs, val_loss, 'r', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # 정확도 그래프
    plt.subplot(2, 2, 2)
    plt.plot(epochs, accuracy, 'b', label='Training Accuracy')
    plt.plot(epochs, val_accuracy, 'r', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # IoU 그래프
    plt.subplot(2, 2, 3)
    plt.plot(epochs, iou, 'b', label='Training IoU')
    plt.plot(epochs, val_iou, 'r', label='Validation IoU')
    plt.title('Training and Validation IoU')
    plt.xlabel('Epochs')
    plt.ylabel('IoU')
    plt.legend()

    # F1 Score 그래프
    plt.subplot(2, 2, 4)
    plt.plot(epochs, f1_score, 'b', label='Training F1 Score')
    plt.plot(epochs, val_f1_score, 'r', label='Validation F1 Score')
    plt.title('Training and Validation F1 Score')
    plt.xlabel('Epochs')
    plt.ylabel('F1 Score')
    plt.legend()

    plt.tight_layout()
    plt.show()


plot_history(history)