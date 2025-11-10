import numpy as np
import tensorflow as tf
import sys
sys.path.append('..')
from config import STAGE1_X_NPY, STAGE1_Y_NPY, STAGE1_SAVE_PATH

# Load model
model = tf.keras.models.load_model(f"{STAGE1_SAVE_PATH}/simple_model.h5")

# Load test data
X = np.load(STAGE1_X_NPY)
y = np.load(STAGE1_Y_NPY)

if len(X.shape) == 3:
    X = np.expand_dims(X, axis=-1)

# Make predictions
predictions = model.predict(X[:10])  # Predict first 10 samples
predicted_classes = np.argmax(predictions, axis=1)

print("Predictions for first 10 samples:")
for i in range(10):
    print(f"Sample {i+1}: Predicted class {predicted_classes[i]}, Actual class {y[i]}")

# Model summary
print(f"\nModel loaded successfully!")
print(f"Input shape: {X.shape}")
print(f"Number of classes: {len(np.unique(y))}")
model.summary()