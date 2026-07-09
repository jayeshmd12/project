import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import pickle

# ---------------- SETTINGS ----------------
IMG_SIZE = (64, 64)
EPOCHS = 10
BATCH_SIZE = 16

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "static", "dataset")

print("Dataset path:", DATASET_PATH)

# ---------------- LOAD DATA ----------------
def load_data():
    images = []
    labels = []

    if not os.path.exists(DATASET_PATH):
        raise Exception("❌ Dataset folder not found")

    files = [f for f in os.listdir(DATASET_PATH)
             if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.webp'))]

    if len(files) == 0:
        raise Exception("❌ No images found")

    print("Total images found:", len(files))

    # ✅ AUTO LABELING
    for i, fname in enumerate(files):
        img_path = os.path.join(DATASET_PATH, fname)

        try:
            img = tf.keras.preprocessing.image.load_img(
                img_path,
                target_size=IMG_SIZE,
                color_mode='grayscale'
            )

            img = tf.keras.preprocessing.image.img_to_array(img)
            img = img / 255.0

            images.append(img)

            # 🔥 assign label automatically
            labels.append(i % 10)  # 10 classes (0–9)

        except:
            print("Skipping:", fname)

    return np.array(images), np.array(labels), 10


# ---------------- LOAD ----------------
X, y, num_classes = load_data()

print("Total images:", len(X))

# ---------------- SHUFFLE ----------------
indices = np.arange(len(X))
np.random.shuffle(indices)

X = X[indices]
y = y[indices]

# ---------------- SPLIT ----------------
split = int(0.8 * len(X))

X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

print("Train:", len(X_train), "| Validation:", len(X_val))

# ---------------- MODEL ----------------
model = models.Sequential([
    layers.Input(shape=(64,64,1)),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),

    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ---------------- TRAIN ----------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# ---------------- SAVE ----------------
os.makedirs("model", exist_ok=True)

model.save("model/model.h5")

logs = {
    "loss": history.history['loss'],
    "val_loss": history.history['val_loss'],
    "accuracy": history.history['accuracy'],
    "val_accuracy": history.history['val_accuracy']
}

with open("model/train_logs.pkl", "wb") as f:
    pickle.dump(logs, f)

print("\n✅ Training Completed Successfully")
