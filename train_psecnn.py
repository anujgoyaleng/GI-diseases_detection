"""
Training Script for PSE-CNN Model
Optimized version with config file integration
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, SeparableConv2D, 
                                     GlobalAveragePooling2D, Reshape, multiply,
                                     Dense, Dropout, Flatten, BatchNormalization,
                                     Activation, Concatenate, Input)
from sklearn.model_selection import train_test_split
import time
import sys

# Enable mixed precision training for faster computation
from tensorflow.keras import mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

# Optimize TensorFlow for CPU performance
tf.config.threading.set_intra_op_parallelism_threads(0)  # Auto-tune
tf.config.threading.set_inter_op_parallelism_threads(0)  # Auto-tune

# Import configuration
sys.path.append('.')
sys.path.append('..')
from config import (STAGE1_X_NPY, STAGE1_Y_NPY, STAGE1_SAVE_PATH, 
                    BATCH_SIZE, EPOCHS, TEST_SIZE, RANDOM_STATE, STAGE3_CLASSES)

print("="*60)
print("  PSE-CNN Training for GI Disease Detection")
print("="*60)
print()

# Check GPU availability
print("Device Information:")
print(f"  TensorFlow version: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"  GPU available: {len(gpus)} GPU(s)")
    for gpu in gpus:
        print(f"    - {gpu}")
else:
    print("  GPU: Not available (using CPU)")
print()

# Load data
print("Loading data...")
images = np.load(STAGE1_X_NPY)
y = np.load(STAGE1_Y_NPY)

# Reshape to add channel dimension (grayscale images)
if len(images.shape) == 3:
    images = np.expand_dims(images, axis=-1)

print(f"  Dataset shape: {images.shape}")
print(f"  Labels shape: {y.shape}")
print(f"  Number of classes: {len(np.unique(y))}")
print()

# Split data
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    images, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=TEST_SIZE, stratify=y_train, random_state=RANDOM_STATE
)

print(f"  Training set: {X_train.shape}")
print(f"  Validation set: {X_val.shape}")
print(f"  Test set: {X_test.shape}")
print()

# Define Squeeze and Excite block
def squeeze_excite_block(input_layer, ratio=16):
    filters = input_layer.shape[-1]
    se = GlobalAveragePooling2D()(input_layer)
    se = Reshape((1, 1, filters))(se)
    se = Dense(filters // ratio, activation='relu', kernel_initializer='he_normal', use_bias=False)(se)
    se = Dense(filters, activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(se)
    se = multiply([input_layer, se])
    return se

# Build PSE-CNN model
print("Building PSE-CNN model...")
input_shape = images.shape[1:]
inp = Input(shape=input_shape)

# Parallel convolutions with SE blocks (OPTIMIZED: fewer kernels, fewer filters)
convs = []
parallel_kernels = [7, 5, 3]  # Reduced from [11, 9, 7, 5, 3]
for k in parallel_kernels:
    conv = SeparableConv2D(128, k, padding='same', activation='relu')(inp)  # Reduced from 256 to 128
    conv = squeeze_excite_block(conv)
    convs.append(conv)

out = Concatenate()(convs)
conv_model = Model(inputs=inp, outputs=out)

# Build full model
model = tf.keras.Sequential()
model.add(conv_model)

model.add(SeparableConv2D(64, (3, 3), padding='same'))  # Reduced from 128
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(SeparableConv2D(32, (3, 3), padding='same'))  # Reduced from 64
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(SeparableConv2D(16, (3, 3), padding='same', name='lastconv'))  # Reduced from 32
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.4))  # Reduced dropout

model.add(Flatten())
model.add(Dense(512, activation='relu'))  # Reduced from 1024
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(128, activation='relu', name='DenseLastPL'))  # Reduced from 200
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(STAGE3_CLASSES, activation='softmax'))

# Compile model
model.compile(
    loss='sparse_categorical_crossentropy',
    metrics=['acc'],
    optimizer='adam'
)

print()
model.summary()
print()

# Setup callbacks
model_path = f"{STAGE1_SAVE_PATH}/PSECNN.h5"
history_path = f"{STAGE1_SAVE_PATH}/PSECNN_history.csv"

mc = ModelCheckpoint(
    model_path,
    monitor='val_acc',
    save_best_only=True,
    mode='max',
    verbose=1
)

# Early stopping to avoid unnecessary training
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_acc',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# Reduce learning rate when validation accuracy plateaus
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_acc',
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

csv_logger = CSVLogger(history_path, separator=',', append=False)
callbacks = [mc, csv_logger, early_stop, reduce_lr]

print(f"Model will be saved to: {model_path}")
print(f"History will be saved to: {history_path}")
print()

# Train model
print("="*60)
print("  Starting Training")
print("="*60)
print(f"  Epochs: {EPOCHS}")
print(f"  Batch size: {BATCH_SIZE}")
print()

start = time.time()

# Create data generators for better memory efficiency
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
train_dataset = train_dataset.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
val_dataset = val_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    verbose=1,
    validation_data=val_dataset,
    callbacks=callbacks
)

end = time.time()
elapsed = end - start

print()
print("="*60)
print("  Training Complete!")
print("="*60)
print(f"  Total time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
print(f"  Time per epoch: {elapsed/EPOCHS:.2f} seconds")
print()

# Save final model
final_model_path = f"{STAGE1_SAVE_PATH}/LastPSECNN.h5"
model.save(final_model_path)
print(f"✓ Final model saved to: {final_model_path}")
print()

# Plot training history
print("Generating training plots...")

# Load history from CSV
training_history = pd.read_csv(history_path)

# Loss plot
plt.figure(figsize=(10, 6))
plt.plot(training_history['loss'], label='Training Loss')
plt.plot(training_history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('PSE-CNN Training and Validation Loss')
plt.legend()
plt.grid(True)
loss_plot_path = f"{STAGE1_SAVE_PATH}/Loss_PSECNN.png"
plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight')
print(f"✓ Loss plot saved to: {loss_plot_path}")

# Accuracy plot
plt.figure(figsize=(10, 6))
plt.plot(training_history['acc'], label='Training Accuracy')
plt.plot(training_history['val_acc'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('PSE-CNN Training and Validation Accuracy')
plt.legend()
plt.grid(True)
acc_plot_path = f"{STAGE1_SAVE_PATH}/Accuracy_PSECNN.png"
plt.savefig(acc_plot_path, dpi=300, bbox_inches='tight')
print(f"✓ Accuracy plot saved to: {acc_plot_path}")

print()
print("="*60)
print("  Training Summary")
print("="*60)
print(f"  Best validation accuracy: {max(training_history['val_acc']):.4f}")
print(f"  Final training accuracy: {training_history['acc'].iloc[-1]:.4f}")
print(f"  Final validation accuracy: {training_history['val_acc'].iloc[-1]:.4f}")
print()
print("Next steps:")
print("  1. Run: python test.py")
print("  2. Run: python feature_visualization.py")
print("="*60)
