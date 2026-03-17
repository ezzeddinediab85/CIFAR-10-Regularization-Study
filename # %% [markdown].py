# %% [markdown]
# yaa oumayma walahh shih bel ai ama enaa methakem w fehem fech kaaed naaml, w bekhlef hedhaa naarf li howa asl mais mani khdemtou kodemek  w dhaali habit nekhdem al projet hedha lkitou al kaggle fihh taa corona

# %%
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

# %%
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
print("✅ Seeds fixed for reproducibility. Seed =", SEED)

# %%
DATASET_PATH = r"C:\Users\ezzed\Downloads\archive (1)\xray_dataset_covid19"

# %%
IMG_HEIGHT = 224
IMG_WIDTH  = 224
IMG_SIZE   = (IMG_HEIGHT, IMG_WIDTH)
CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, CHANNELS)
BATCH_SIZE = 32 
EPOCHS     = 30 
LEARNING_RATE = 1e-4

# %%
CLASS_NAMES = ['COVID19', 'NORMAL']

# %%
# Fix for Jupyter Notebook: __file__ is not defined
try:
    notebook_dir = os.path.dirname(__file__)
except NameError:
    notebook_dir = os.getcwd()

MODEL_SAVE_PATH = os.path.join(notebook_dir, "covid_cnn_model.h5")


# %%
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"\n  ✅ GPU detected: {gpus}")
    print("     TensorFlow will use the GPU for training.")
else:
    print("\n  ⚠️  No GPU detected. Training will use the CPU.")

# %%
TRAIN_PATH = os.path.join(DATASET_PATH, 'train')
TEST_PATH  = os.path.join(DATASET_PATH, 'test')


# %%
print("\n  CLASS BALANCE ANALYSIS:")
train_class_counts = {}
for cls in os.listdir(TRAIN_PATH):
    cls_path = os.path.join(TRAIN_PATH, cls)
    if os.path.isdir(cls_path):
        count = len([f for f in os.listdir(cls_path)
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        train_class_counts[cls] = count

total_train = sum(train_class_counts.values())
for cls, count in train_class_counts.items():
    pct = (count / total_train) * 100
    bar = '█' * int(pct // 5)  # Simple ASCII bar chart
    print(f"    {cls:<12}: {count:>4} images  {bar}  ({pct:.1f}%)")


# %%
counts = list(train_class_counts.values())
if len(counts) == 2:
    ratio = max(counts) / min(counts)
    if ratio > 1.5:
        print(f"\n  ⚠️  Class imbalance detected! Ratio = {ratio:.2f}x")
    else:
        print(f"\n  ✅ Classes are reasonably balanced (ratio = {ratio:.2f}x). No adjustment needed.")

# %%
train_datagen = ImageDataGenerator(
    rescale            = 1.0 / 255.0,   # Normalization (same as before)
    validation_split   = 0.20,          # Same 80/20 split as Step 3

    # --- Augmentation parameters ---
    rotation_range     = 15,            # Rotate ±15°
    width_shift_range  = 0.10,          # Shift left/right up to 10%
    height_shift_range = 0.10,          # Shift up/down up to 10%
    zoom_range         = 0.10,          # Zoom in/out up to 10%
    horizontal_flip    = True,          # Mirror left-right (50% chance)
    brightness_range   = [0.8, 1.2],    # Darken or brighten slightly
    fill_mode          = 'nearest'      # Fill empty border pixels
)

val_test_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0     # Same normalization, nothing else
)
train_generator = train_datagen.flow_from_directory(
    directory   = TRAIN_PATH,
    target_size = IMG_SIZE,
    color_mode  = 'rgb',
    batch_size  = BATCH_SIZE,
    class_mode  = 'binary',
    subset      = 'training',
    shuffle     = True,
    seed        = SEED
)

val_generator = train_datagen.flow_from_directory(
    directory   = TRAIN_PATH,
    target_size = IMG_SIZE,
    color_mode  = 'rgb',
    batch_size  = BATCH_SIZE,
    class_mode  = 'binary',
    subset      = 'validation',
    shuffle     = False,
    seed        = SEED
)
test_generator = val_test_datagen.flow_from_directory(
    directory    = TEST_PATH,
    target_size  = IMG_SIZE,
    color_mode   = 'rgb',
    batch_size   = BATCH_SIZE,
    class_mode   = 'binary',
    shuffle      = False             # ← CRITICAL: must be False for evaluation
)

print("\n  ✅ Augmented train_datagen created.")
print(f"     Training images  : {train_generator.samples}")
print(f"     Validation images: {val_generator.samples}")


# %%
TRAIN_STEPS = len(train_generator)
VAL_STEPS   = len(val_generator)
TEST_STEPS  = len(test_generator)

print(f"\n  Steps saved: TRAIN={TRAIN_STEPS}, VAL={VAL_STEPS}, TEST={TEST_STEPS}")

# %%
# Store class index map for later use in prediction step
CLASS_INDICES = train_generator.class_indices
# Reverse it: {0: 'COVID19', 1: 'NORMAL'} — easier to decode predictions
INDEX_TO_CLASS = {v: k for k, v in CLASS_INDICES.items()}
print(f"\n  Prediction decoder: {INDEX_TO_CLASS}")

# %%
model = Sequential(name="COVID19_CNN")

# %%
# --- Layer 1: Conv2D ---
# filters=32     → Learn 32 different feature detectors (filters/kernels)
#                  Each filter slides across the image looking for a specific pattern.
#                  After this layer you get 32 "feature maps" showing where each
#                  pattern was found in the image.
# kernel_size=3  → Each filter covers a 3×3 pixel window (a small patch)
# activation='relu' → Rectified Linear Unit: max(0, x)
#                    Kills negative activations (makes features either "found" or "not found")
#                    ReLU is the standard choice for hidden layers — fast & effective
# padding='same' → Add zeros around the border so the output has the SAME spatial size
#                  as the input. Without this, each conv layer would shrink the image.
# input_shape    → Only specified on the FIRST layer. Tells Keras the expected input dimensions.
model.add(Conv2D(filters=32, kernel_size=(3, 3), activation='relu',
                 padding='same', input_shape=INPUT_SHAPE))
# Output shape: (224, 224, 32) — same spatial size, 32 feature maps

# --- Layer 2: BatchNormalization ---
# Normalizes the output of the conv layer (mean≈0, std≈1) across the batch.
# Benefits:
#   1. Reduces internal covariate shift (stabilizes training)
#   2. Acts as a mild regularizer (reduces overfitting slightly)
#   3. Allows higher learning rates → faster convergence
# Rule of thumb: Always add BatchNorm after Conv2D (and before activation ideally,
#                but after is also very common and works well in practice).
model.add(BatchNormalization())

# --- Layer 3: MaxPooling2D ---
# pool_size=(2,2) → Takes a 2×2 window and keeps only the MAXIMUM value.
#                   This reduces spatial dimensions by half: 224×224 → 112×112
# Purpose:
#   1. Reduces computation (fewer pixels to process in next layer)
#   2. Provides translation invariance: if a feature (edge) is slightly shifted,
#      the model still detects it because MaxPool finds the strongest signal in
#      a local neighborhood.
model.add(MaxPooling2D(pool_size=(2, 2)))
# Output shape: (112, 112, 32)

# --- Layer 4: Dropout ---
# rate=0.25 → During training, randomly set 25% of neurons to zero.
#              In each forward pass, a DIFFERENT random 25% is disabled.
# Purpose: Prevents co-adaptation — neurons can't rely on specific neighbors.
#          Forces the network to learn redundant representations → more robust.
# IMPORTANT: Dropout is DISABLED during prediction/evaluation automatically by Keras.
model.add(Dropout(rate=0.25))


# ===========================================================================
# CONVOLUTIONAL BLOCK 2
# ===========================================================================
# Purpose: Detect MID-LEVEL features — textures, blobs, simple shapes.
#          At this point the model combines primitive features from Block 1
#          into more complex patterns (e.g., "curved edge" from "many edges").

model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu', padding='same'))
# filters=64 → We double the filters with each block (32 → 64 → 128)
#              Why? As spatial size decreases, we increase depth (more feature types)
#              to compensate and preserve representational capacity.
# Output shape: (112, 112, 64)

model.add(BatchNormalization())

model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu', padding='same'))
# Adding a second conv layer within the block gives the model more depth to
# learn complex combinations without reducing spatial size again yet.
# Output shape: (112, 112, 64)

model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2, 2)))
# Output shape: (56, 56, 64)

model.add(Dropout(rate=0.25))


# ===========================================================================
# CONVOLUTIONAL BLOCK 3
# ===========================================================================
# Purpose: Detect HIGH-LEVEL features — complex, abstract patterns.
#          In medical imaging these correspond to:
#            - Ground-glass opacities (COVID hallmark)
#            - Bilateral involvement patterns
#            - Consolidation zones
#          The model doesn't know these names, but it learns to detect
#          the pixel patterns that correlate with the COVID19 label.

model.add(Conv2D(filters=128, kernel_size=(3, 3), activation='relu', padding='same'))
# filters=128 → Again doubled. Deeper features need more representational power.
# Output shape: (56, 56, 128)

model.add(BatchNormalization())

model.add(Conv2D(filters=128, kernel_size=(3, 3), activation='relu', padding='same'))
model.add(BatchNormalization())

model.add(MaxPooling2D(pool_size=(2, 2)))
# Output shape: (28, 28, 128)

model.add(Dropout(rate=0.30))
# Slightly higher dropout here because we have many more parameters in this block


# ===========================================================================
# TRANSITION: 2D → 1D (Bridge between Conv and Dense)
# ===========================================================================

# --- Flatten ---
# At this point we have a 3D tensor: (28, 28, 128) = 100,352 values.
# Dense layers expect a 1D vector. Flatten collapses all dimensions into one.
# 28 × 28 × 128 = 100,352 → becomes a vector of length 100,352
# No learnable parameters — pure reshaping operation.
model.add(Flatten())
# Output shape: (100352,)


# ===========================================================================
# FULLY CONNECTED (DENSE) LAYERS — The "Classifier" Head
# ===========================================================================
# The conv layers are the "feature extractor" (they see WHERE features are).
# The dense layers are the "classifier" (they decide WHAT the features mean).

# --- Dense 1 ---
# units=256 → 256 neurons, each connected to ALL 100,352 input values.
#             Learns complex combinations of all detected features.
# activation='relu' → Same as conv layers: non-linearity that enables learning.
model.add(Dense(units=256, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(rate=0.50))
# Higher dropout (50%) in dense layers because they have MANY more parameters
# and are more prone to overfitting. This is standard practice.

# --- Dense 2 (optional bottleneck) ---
model.add(Dense(units=128, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(rate=0.50))


# ===========================================================================
# OUTPUT LAYER — The Final Prediction
# ===========================================================================
# units=1        → Single output neuron for binary classification
# activation='sigmoid' → Squashes output to range [0.0, 1.0]
#                         Value = probability of belonging to Class 1 (NORMAL)
#
# Interpretation:
#   output ≥ 0.5 → predicted class = NORMAL  (index 1)
#   output <  0.5 → predicted class = COVID19 (index 0)
#
# Why sigmoid and not softmax?
#   Binary problem (2 classes) → sigmoid + 1 output neuron
#   Multi-class (3+ classes)   → softmax + N output neurons
model.add(Dense(units=1, activation='sigmoid'))


# ---------------------------------------------------------------------------
# 5B. DISPLAY MODEL SUMMARY
# ---------------------------------------------------------------------------
# model.summary() prints:
#   - Each layer name and type
#   - Output shape at each layer (how tensor dimensions flow)
#   - Number of learnable parameters per layer
#   - Total parameter count
#
# READ THE SUMMARY CAREFULLY:
#   "Output Shape" — Watch how spatial dims shrink: 224→112→56→28→Flatten
#   "Param #"      — Large numbers in Dense layers are normal
#   "Total params" — Should be in the millions for a meaningful CNN

print("\n  Model Summary:")
model.summary()

# Count and print total parameters
total_params     = model.count_params()
trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
print(f"\n  Total parameters    : {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")


# %%
optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(
    optimizer = optimizer,
    loss      = 'binary_crossentropy',
    metrics   = [
        'accuracy',
        tf.keras.metrics.AUC(name='auc')   # Track AUC alongside accuracy
    ]
)

print("\n  ✅ Model compiled successfully!")
print(f"     Optimizer : Adam  (lr={LEARNING_RATE})")
print(f"     Loss      : binary_crossentropy")
print(f"     Metrics   : accuracy, AUC")

# %%
n_total  = train_generator.samples
n_covid  = train_class_counts.get('COVID19', n_total // 2)
n_normal = train_class_counts.get('NORMAL',  n_total // 2)

# %%
covid_idx  = CLASS_INDICES.get('COVID19', 0)
normal_idx = CLASS_INDICES.get('NORMAL',  1)

class_weight = {
    covid_idx  : n_total / (2.0 * n_covid),    # weight for COVID19
    normal_idx : n_total / (2.0 * n_normal),   # weight for NORMAL
}
print(f"\n  Class weights (to handle imbalance):")
for idx, w in class_weight.items():
    cls_name = INDEX_TO_CLASS.get(idx, str(idx))
    print(f"    Class '{cls_name}' (index {idx}): weight = {w:.4f}")


# %%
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
print("✅ EarlyStopping     (patience=7, restore_best_weights=True)")
print("✅ ModelCheckpoint   (save best val_loss weights -> best_weights.weights.h5)")
print("✅ ReduceLROnPlateau (factor=0.5, patience=3)")

# %%
print("\n  Starting training... (this may take several minutes on CPU)")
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


