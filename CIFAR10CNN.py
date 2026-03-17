# libraries used
import os          
import random      
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,        # 2D Convolutional Layer — learns spatial features (edges, textures)
    MaxPooling2D,  # Downsamples feature maps — reduces size, retains key information
    Flatten,       # Converts 2D feature maps into a 1D vector for the dense layers
    Dense,         # Fully-connected layer — learns high-level combinations of features
    Dropout,       # Regularization — randomly disables neurons during training to prevent overfitting
    BatchNormalization  # Normalizes layer outputs — stabilizes and speeds up training
)
from tensorflow.keras.callbacks import (
    EarlyStopping,    # Stops training when validation loss stops improving (prevents overfitting)
    ModelCheckpoint,  # Saves the best model weights to disk automatically during training
    ReduceLROnPlateau # Reduces learning rate when training plateaus (fine-tunes convergence)
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model
from sklearn.metrics import (
    classification_report,  # Precision, Recall, F1-score per class
    confusion_matrix,       # Table: actual vs. predicted labels
    roc_auc_score           # Area Under the ROC Curve — important for medical diagnostics
)
from tensorflow.keras.preprocessing import image as keras_image

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
print("Seeds fixed for reproducibility. Seed =", SEED)
DATASET_PATH = r"C:\Users\ezzed\OneDrive\Desktop\Datasets\cifar_10"

def load_streamed_npy(filepath):
    """Loads a .npy file containing multiple sequential arrays."""
    file_size = os.path.getsize(filepath)
    # Estimate the number of arrays based on file size
    # 128 bytes header + 3072 bytes data (32x32x3 uint8) = 3200 bytes per array
    num_arrays = file_size // 3200
    print(f"Loading {num_arrays} images from {os.path.basename(filepath)}...")
    
    with open(filepath, 'rb') as f:
        data = np.empty((num_arrays, 32, 32, 3), dtype=np.uint8)
        for i in range(num_arrays):
            try:
                data[i] = np.load(f)
            except Exception:
                # If we encounter an error or EOF early, truncate the array
                data = data[:i]
                break
    return data

X_train = load_streamed_npy(os.path.join(DATASET_PATH, "train.npy"))
X_test = load_streamed_npy(os.path.join(DATASET_PATH, "test.npy"))
y_train = pd.read_csv(os.path.join(DATASET_PATH, "trainLabels.csv"))

# Default size for CIFAR-10 is 32x32. Change this if you want to resize.
IMG_HEIGHT = 32
IMG_WIDTH  = 32
IMG_SIZE   = (IMG_HEIGHT, IMG_WIDTH)
CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, CHANNELS)
BATCH_SIZE = 32 
EPOCHS     = 20 
LEARNING_RATE = 1e-4

print("\n  CLASS BALANCE ANALYSIS:")
train_class_counts = {}
train_class_counts = y_train['label'].value_counts().to_dict()
total_train = len(y_train)

for cls, count in train_class_counts.items():
    pct = (count / total_train) * 100
    bar = '=' * int(pct // 2)
    print(f"    {cls:<12}: {count:>5} images  {bar}  ({pct:.1f}%)")
counts = list(train_class_counts.values())

if len(counts) == 2:
    ratio = max(counts) / min(counts)
    if ratio > 1.5:
        print(f"\n  !  Class imbalance detected! Ratio = {ratio:.2f}x")
    else:
        print(f"\n  OK Classes are reasonably balanced (ratio = {ratio:.2f}x). No adjustment needed.")


from sklearn.preprocessing import LabelBinarizer

lb = LabelBinarizer()
y_train_encoded = lb.fit_transform(y_train['label'])

datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = datagen.flow(
    X_train, 
    y_train_encoded, 
    batch_size=BATCH_SIZE, 
    subset='training', 
)

val_generator = datagen.flow(
    X_train, 
    y_train_encoded, 
    batch_size=BATCH_SIZE, 
    subset='validation', 
)

TRAIN_STEPS = len(train_generator)
VAL_STEPS = len(val_generator)

print(f"\n  Steps saved: TRAIN={TRAIN_STEPS}, VAL={VAL_STEPS}")
model = Sequential(name="CIFAR-10")

# --- Layer 1: Conv2D ---
model.add(Conv2D(filters=32, kernel_size=(3, 3), activation='relu',
                 padding='same', input_shape=INPUT_SHAPE))
# --- Layer 2: MaxPooling2D ---
model.add(MaxPooling2D(pool_size=(2, 2)))
# --- Layer 3: Dropout ---
model.add(Dropout(rate=0.25))
# CONVOLUTIONAL BLOCK 2
model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(rate=0.25))
# CONVOLUTIONAL BLOCK 3
model.add(Conv2D(filters=128, kernel_size=(3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(rate=0.30))
# --- Flatten ---
model.add(Flatten())
# FULLY CONNECTED (DENSE) LAYERS — The "Classifier" Head
# --- Dense 1 ---
model.add(Dense(units=256, activation='relu'))
model.add(Dropout(rate=0.50))
# --- Dense 2 (optional bottleneck) ---
model.add(Dense(units=128, activation='relu'))
model.add(Dropout(rate=0.50))
# OUTPUT LAYER — The Final Prediction
model.add(Dense(units=10, activation='softmax'))
# 5B. DISPLAY MODEL SUMMARY
print("\n  Model Summary:")
model.summary()
# Count and print total parameters
total_params     = model.count_params()
trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
print(f"\n  Total parameters    : {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(
    optimizer = optimizer,
    loss      = 'categorical_crossentropy',
    metrics   = [
        'accuracy',
        tf.keras.metrics.AUC(name='auc')   # Track AUC alongside accuracy
    ]
)

print("\n  OK Model compiled successfully!")
print(f"     Optimizer : Adam  (lr={LEARNING_RATE})")
print(f"     Loss      : categorical_crossentropy")
print(f"     Metrics   : accuracy, AUC")

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=7,
    restore_best_weights=True,
    verbose=1
)

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()  # Fallback for Jupyter Notebook

checkpoint = ModelCheckpoint(
    filepath=os.path.join(BASE_DIR, 'best_weights.weights.h5'),
    monitor='val_loss',
    save_best_only=True,
    save_weights_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

print("\nCallbacks configured:")
print("OK EarlyStopping     (patience=7, restore_best_weights=True)")
print("OK ModelCheckpoint   (save best val_loss weights -> best_weights.weights.h5)")
print("OK ReduceLROnPlateau (factor=0.5, patience=3)")

print("\n  Starting training... (this may take several minutes on CPU)")
print("  Watch for val_loss decreasing each epoch — that means the model is learning.\n")

history = model.fit(
    train_generator,
    steps_per_epoch  = TRAIN_STEPS,
    epochs           = EPOCHS,
    validation_data  = val_generator,
    validation_steps = VAL_STEPS,
    callbacks        = [early_stopping, checkpoint, reduce_lr]
)

print("\n  OK Training complete!")
print(f"  Epochs trained        : {len(history.history['loss'])}")
print(f"  Best val_loss         : {min(history.history['val_loss']):.4f}")
print(f"  Best val_accuracy     : {max(history.history['val_accuracy']):.4f}")
if 'val_auc' in history.history:
    print(f"  Best val_AUC          : {max(history.history['val_auc']):.4f}")

# print("\n  Starting training... (this may take several minutes on CPU)")
print("  Watch for val_loss decreasing each epoch — that means the model is learning.\n")

history = model.fit(
    train_generator,
    steps_per_epoch  = TRAIN_STEPS,
    epochs           = EPOCHS,
    validation_data  = val_generator,
    validation_steps = VAL_STEPS,
    class_weight     = class_weight,
    callbacks        = [early_stopping, checkpoint, reduce_lr]
)

print("\n  ✅ Training complete!")
print(f"  Epochs trained        : {len(history.history['loss'])}")
print(f"  Best val_loss         : {min(history.history['val_loss']):.4f}")
print(f"  Best val_accuracy     : {max(history.history['val_accuracy']):.4f}")
if 'val_auc' in history.history:
    print(f"  Best val_AUC          : {max(history.history['val_auc']):.4f}")

#print("\n  Starting training... (this may take several minutes on CPU)")
print("  Watch for val_loss decreasing each epoch — that means the model is learning.\n")

history = model.fit(
    train_generator,
    steps_per_epoch  = TRAIN_STEPS,
    epochs           = EPOCHS,
    validation_data  = val_generator,
    validation_steps = VAL_STEPS,
    class_weight     = class_weight,
    callbacks        = [early_stopping, checkpoint, reduce_lr]
)

print("\n  ✅ Training complete!")
print(f"  Epochs trained        : {len(history.history['loss'])}")
print(f"  Best val_loss         : {min(history.history['val_loss']):.4f}")
print(f"  Best val_accuracy     : {max(history.history['val_accuracy']):.4f}")
if 'val_auc' in history.history:
    print(f"  Best val_AUC          : {max(history.history['val_auc']):.4f}")
#accuracy: 0.5824 - auc: 0.9205 - loss: 1.1832 - 
# val_accuracy: 0.6318 - val_auc: 0.9392 - val_loss: 1.0471 - learning_rate: 1.0000e-04