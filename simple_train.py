import warnings
warnings.filterwarnings("ignore")
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import *
from sklearn.model_selection import train_test_split
import sys

# Disable mixed precision for stability
tf.config.optimizer.set_jit(False)

sys.path.append('..')
from config import STAGE1_X_NPY, STAGE1_Y_NPY, STAGE1_SAVE_PATH, BATCH_SIZE, EPOCHS, TEST_SIZE, RANDOM_STATE, STAGE3_CLASSES

print("Loading data...")
images = np.load(STAGE1_X_NPY)
y = np.load(STAGE1_Y_NPY)

if len(images.shape) == 3:
    images = np.expand_dims(images, axis=-1)

print(f"Dataset: {images.shape}, Labels: {y.shape}, Classes: {len(np.unique(y))}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(images, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=TEST_SIZE, stratify=y_train, random_state=RANDOM_STATE)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# Simple CNN model
model = tf.keras.Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=images.shape[1:]),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(STAGE3_CLASSES, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
print("\nModel built successfully!")
model.summary()

# Train
print(f"\nStarting training for {EPOCHS} epochs...")
history = model.fit(
    X_train, y_train,
    batch_size=64,  # Smaller batch size for stability
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    verbose=1
)

# Save model
model_path = f"{STAGE1_SAVE_PATH}/simple_model.h5"
model.save(model_path)
print(f"\nModel saved to: {model_path}")

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")