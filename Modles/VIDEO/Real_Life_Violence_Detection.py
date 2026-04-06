# Generated from: Real_Life_Violence_Detection.ipynb
# Converted at: 2026-03-14T11:14:53.013Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# # 🔴 Real Life Violence Situations Detection
# ### CNN-LSTM Model for Video Classification
# 
# **Dataset:** [Real Life Violence Situations Dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset)
# 
# - **1000 Violence videos** (real street fights)
# - **1000 Non-Violence videos** (normal activities)
# 
# **Architecture:** MobileNetV2 (feature extractor) + LSTM (temporal modeling)
# 
# **⚡ Speed Optimization:** Features are pre-extracted from MobileNetV2 in one pass,
# then only a lightweight LSTM is trained. Total time: **~20–25 minutes** on Colab free tier.
# 
# ---


# ## 1. Setup & Install Dependencies


!pip install -q kaggle opencv-python-headless

# ## 2. Download Dataset from Kaggle
# 
# **Instructions:**
# 1. Go to [Kaggle Account Settings](https://www.kaggle.com/settings/account)
# 2. Click **"Create New Token"** to download `kaggle.json`
# 3. Upload it when prompted below


import os
from google.colab import files

print("📁 Upload your kaggle.json file:")
uploaded = files.upload()

os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
!mv kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
print("✅ Kaggle API configured successfully!")

!kaggle datasets download -d mohamedmustafa/real-life-violence-situations-dataset --force
print("\n✅ Dataset downloaded!")

import zipfile
from tqdm import tqdm

zip_path = 'real-life-violence-situations-dataset.zip'
extract_path = 'dataset'

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    members = zip_ref.namelist()
    print(f"📦 Extracting {len(members)} files...")
    for member in tqdm(members, desc="Extracting"):
        zip_ref.extract(member, extract_path)

print("✅ Dataset extracted!")
os.remove(zip_path)
print("🗑️ Cleaned up zip file.")

# Explore dataset structure
for root, dirs, file_list in os.walk('dataset'):
    level = root.replace('dataset', '').count(os.sep)
    indent = ' ' * 2 * level
    print(f'{indent}📂 {os.path.basename(root)}/ ({len(file_list)} files)')
    if level >= 2:
        continue

# ## 3. Import Libraries


import numpy as np
import cv2
import os
import gc
import random
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)

from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")

# ## 4. Configuration


# ===== CONFIGURATION =====
IMG_HEIGHT = 96
IMG_WIDTH = 96
MAX_FRAMES = 10           # 10 frames per video (fast extraction)
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

CLASS_NAMES = ['NonViolence', 'Violence']
NUM_CLASSES = len(CLASS_NAMES)

print("⚙️ Configuration:")
print(f"   Frame size: {IMG_HEIGHT}x{IMG_WIDTH}")
print(f"   Frames per video: {MAX_FRAMES}")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Epochs: {EPOCHS}")
print(f"   Classes: {CLASS_NAMES}")

# ## 5. Find Dataset & Prepare Paths


def find_dataset_dirs(base_path='dataset'):
    violence_dir = None
    nonviolence_dir = None
    for root, dirs, _ in os.walk(base_path):
        for d in dirs:
            d_lower = d.lower().replace(' ', '').replace('-', '').replace('_', '')
            if d_lower == 'violence' and violence_dir is None:
                violence_dir = os.path.join(root, d)
            elif d_lower == 'nonviolence' and nonviolence_dir is None:
                nonviolence_dir = os.path.join(root, d)
    print(f"📂 Violence dir: {violence_dir}")
    print(f"📂 NonViolence dir: {nonviolence_dir}")
    return violence_dir, nonviolence_dir

violence_dir, nonviolence_dir = find_dataset_dirs()

video_ext = ('.mp4', '.avi', '.mkv', '.mov', '.wmv')
violence_videos = sorted([os.path.join(violence_dir, f) for f in os.listdir(violence_dir)
                          if f.lower().endswith(video_ext)])
nonviolence_videos = sorted([os.path.join(nonviolence_dir, f) for f in os.listdir(nonviolence_dir)
                             if f.lower().endswith(video_ext)])

# Build paths + labels
all_paths = nonviolence_videos + violence_videos
all_labels = [0]*len(nonviolence_videos) + [1]*len(violence_videos)

print(f"\n🎬 Violence: {len(violence_videos)} | NonViolence: {len(nonviolence_videos)}")
print(f"📊 Total: {len(all_paths)} videos")

# ## 6. Visualize Sample Frames


def extract_frames(video_path, max_frames=MAX_FRAMES, img_size=(IMG_HEIGHT, IMG_WIDTH)):
    """Extract uniformly-spaced frames from a video."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None

    indices = np.linspace(0, total_frames - 1, max_frames, dtype=int) if total_frames >= max_frames else list(range(total_frames))
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (img_size[1], img_size[0]))
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)
    cap.release()

    if len(frames) == 0:
        return None
    while len(frames) < max_frames:
        frames.append(frames[-1])
    return np.array(frames[:max_frames], dtype=np.float32)

# Quick visualization (load only 4 videos)
fig, axes = plt.subplots(4, 5, figsize=(16, 12))
fig.suptitle('Sample Video Frames', fontsize=16, fontweight='bold')
sample_idx = random.sample(range(len(all_paths)), 4)
for i, idx in enumerate(sample_idx):
    frames = extract_frames(all_paths[idx])
    if frames is None:
        continue
    show_idx = np.linspace(0, len(frames)-1, 5, dtype=int)
    for j, fi in enumerate(show_idx):
        axes[i, j].imshow(frames[fi])
        axes[i, j].axis('off')
        if j == 0:
            lbl = CLASS_NAMES[all_labels[idx]]
            clr = 'red' if all_labels[idx] == 1 else 'green'
            axes[i, j].set_title(lbl, color=clr, fontweight='bold', fontsize=12)
    del frames
plt.tight_layout()
plt.show()
gc.collect()
print("")

# Class distribution
fig, ax = plt.subplots(figsize=(6, 4))
counts = Counter(all_labels)
bars = ax.bar(CLASS_NAMES, [counts[0], counts[1]], color=['#2ecc71', '#e74c3c'], edgecolor='black')
for bar, count in zip(bars, [counts[0], counts[1]]):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
            str(count), ha='center', fontweight='bold', fontsize=13)
ax.set_title('Class Distribution', fontsize=14, fontweight='bold')
ax.set_ylabel('Number of Videos')
plt.tight_layout()
plt.show()

# ## 7. Pre-Extract CNN Features (One-Time Pass)
# 
# **🔑 This is the key speedup:**
# - Run MobileNetV2 **once** on every video frame (no backpropagation)
# - Save the extracted features (small vectors, not full images)
# - Then train **only a lightweight LSTM** on these features → trains in **~2 minutes**
# 
# **Why this is fast:**
# | Step | Old approach | This approach |
# |------|------------|---------------|
# | CNN feature extraction | Every epoch × every batch | **Once only** (~15 min) |
# | LSTM training | With full CNN backprop (5+ hours) | On pre-extracted features (**~2 min**) |
# | **Total** | **5+ hours → timeout** | **~20 minutes** |


# Load MobileNetV2 as a FROZEN feature extractor
feature_extractor = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    pooling='avg'  # Global average pooling → outputs 1280-dim vector per frame
)
feature_extractor.trainable = False  # Completely frozen

print(f"✅ MobileNetV2 loaded (frozen)")
print(f"   Output per frame: {feature_extractor.output_shape[-1]}-dim vector")
print(f"   Output per video: ({MAX_FRAMES}, {feature_extractor.output_shape[-1]})")

# Extract features from ALL videos
# This runs MobileNetV2 once per video (no backprop = fast)
print("🧠 Extracting CNN features from all videos...")
print("⏳ This takes ~15 minutes (one-time only, no training yet)\n")

all_features = []  # Will store (num_videos, MAX_FRAMES, 1280)
valid_labels = []
failed = 0

for i, (path, label) in enumerate(tqdm(zip(all_paths, all_labels),
                                        total=len(all_paths),
                                        desc="Extracting features")):
    frames = extract_frames(path)
    if frames is None:
        failed += 1
        continue

    # Extract features for all frames at once (batch prediction, no gradients)
    features = feature_extractor.predict(frames, verbose=0, batch_size=MAX_FRAMES)
    # features shape: (MAX_FRAMES, 1280)
    all_features.append(features)
    valid_labels.append(label)

    del frames, features

    # Periodic garbage collection
    if (i + 1) % 100 == 0:
        gc.collect()

X_features = np.array(all_features, dtype=np.float32)
y_labels = np.array(valid_labels)

del all_features, valid_labels
gc.collect()

print(f"\n✅ Feature extraction complete!")
print(f"   Processed: {len(X_features)} videos | Failed: {failed}")
print(f"   Feature shape: {X_features.shape}")
print(f"   → (videos, frames_per_video, feature_dim)")
print(f"   Memory: {X_features.nbytes / (1024**2):.1f} MB (vs ~3.75 GB for raw frames!)")

# Free the CNN from memory — we don't need it anymore!
del feature_extractor
tf.keras.backend.clear_session()
gc.collect()
print("🗑️ CNN removed from memory. Only lightweight features remain.")

# ## 8. Train/Validation/Test Split


# Split: 70% train, 15% validation, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X_features, y_labels, test_size=0.30, random_state=SEED, stratify=y_labels
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)

y_train_cat = to_categorical(y_train, NUM_CLASSES)
y_val_cat = to_categorical(y_val, NUM_CLASSES)
y_test_cat = to_categorical(y_test, NUM_CLASSES)

del X_features, X_temp, y_temp
gc.collect()

print("📊 Data Split:")
print(f"   Train:      {X_train.shape[0]} samples | {Counter(y_train)}")
print(f"   Validation: {X_val.shape[0]} samples  | {Counter(y_val)}")
print(f"   Test:       {X_test.shape[0]} samples  | {Counter(y_test)}")
print(f"\n   Feature input shape: {X_train.shape[1:]}")

# ## 9. Build Lightweight LSTM Classifier
# 
# Since features are already extracted, this model is **tiny** and trains in seconds per epoch.
# 
# - Input: `(10, 1280)` — 10 frames × 1280-dim MobileNetV2 features
# - LSTM layers process the temporal sequence
# - Dense layers for final classification


# Build lightweight LSTM classifier (trains on pre-extracted features)
model = models.Sequential([
    layers.Input(shape=(MAX_FRAMES, 1280)),   # Pre-extracted MobileNetV2 features
    layers.LSTM(128, return_sequences=True, dropout=0.3),
    layers.LSTM(64, dropout=0.3),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

total_params = model.count_params()
print(f"\n📊 Total parameters: {total_params:,}")
print(f"   (vs ~3.5M+ with full MobileNetV2 in the loop!)")

# ## 10. Training (~2 minutes!)


my_callbacks = [
    callbacks.EarlyStopping(
        monitor='val_loss', patience=7,
        restore_best_weights=True, verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=3, min_lr=1e-7, verbose=1
    ),
    callbacks.ModelCheckpoint(
        'best_violence_model.keras',
        monitor='val_accuracy', save_best_only=True, verbose=1
    )
]

print("🚀 Training LSTM classifier on pre-extracted features...")
print("⚡ This should take only ~2 minutes!")
print("=" * 50)

history = model.fit(
    X_train, y_train_cat,
    validation_data=(X_val, y_val_cat),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=my_callbacks,
    verbose=1
)

print("\n✅ Training complete!")

# ## 11. Training History Visualization


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2, color='#3498db')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2, color='#e74c3c')
axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2, color='#3498db')
axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2, color='#e74c3c')
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ## 12. Evaluation on Test Set


best_model = keras.models.load_model('best_violence_model.keras')

test_loss, test_accuracy = best_model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\n📊 Test Set Results:")
print(f"   Loss:     {test_loss:.4f}")
print(f"   Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Predictions
y_pred_proba = best_model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_proba, axis=1)

print("\n📋 Classification Report:")
print("=" * 55)
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            annot_kws={'size': 16}, linewidths=0.5)
ax.set_xlabel('Predicted Label', fontsize=13)
ax.set_ylabel('True Label', fontsize=13)
ax.set_title('Confusion Matrix', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()

print("\n📊 Per-Class Accuracy:")
for i, cls in enumerate(CLASS_NAMES):
    cls_acc = cm[i, i] / cm[i].sum()
    print(f"   {cls}: {cls_acc:.4f} ({cls_acc*100:.2f}%)")

# ROC Curve
auc_score = roc_auc_score(y_test, y_pred_proba[:, 1])
fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color='#e74c3c', linewidth=2.5, label=f'ROC Curve (AUC = {auc_score:.4f})')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
ax.fill_between(fpr, tpr, alpha=0.15, color='#e74c3c')
ax.set_xlabel('False Positive Rate', fontsize=13)
ax.set_ylabel('True Positive Rate', fontsize=13)
ax.set_title('ROC Curve', fontsize=15, fontweight='bold')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"\n🎯 AUC Score: {auc_score:.4f}")

# ## 13. Sample Predictions Visualization


# For visualization, we need paths_test to load frames for display
# Split paths the same way as features (same random_state = same split)
all_paths_arr = np.array(all_paths)
all_labels_arr = np.array(all_labels)

# Remove failed videos (keep same valid indices)
# Re-derive valid paths matching X_features order
valid_paths = []
for path in all_paths:
    frames = extract_frames(path)
    if frames is not None:
        valid_paths.append(path)
        del frames
    gc.collect()

# Split same way
_, paths_temp, _, _ = train_test_split(
    valid_paths, y_labels, test_size=0.30, random_state=SEED, stratify=y_labels
)
_, paths_test_list, _, _ = train_test_split(
    paths_temp, y_test, test_size=0.50, random_state=SEED, stratify=np.array([y_labels[valid_paths.index(p)] for p in paths_temp])[:len(y_test)]
)

# Simpler approach - just pick random test videos and predict
print("Note: Showing predictions on random test samples")

# Simplified prediction visualization
num_samples = 6
fig, axes = plt.subplots(num_samples, 5, figsize=(16, 3*num_samples))
fig.suptitle('Model Predictions on Test Videos', fontsize=16, fontweight='bold')

indices = random.sample(range(len(X_test)), min(num_samples, len(X_test)))
for row, idx in enumerate(indices):
    # We have features but need original frames for display
    # Show feature activation as a simple bar for first frame
    true_label = CLASS_NAMES[y_test[idx]]
    pred_label = CLASS_NAMES[y_pred[idx]]
    confidence = y_pred_proba[idx][y_pred[idx]] * 100
    correct = y_test[idx] == y_pred[idx]

    # Show feature patterns across frames
    for col in range(5):
        frame_idx = int(col * MAX_FRAMES / 5)
        feat = X_test[idx][frame_idx]
        feat_img = feat[:1024].reshape(32, 32)
        axes[row, col].imshow(feat_img, cmap='viridis', aspect='auto')
        axes[row, col].axis('off')
        if col == 0:
            color = 'green' if correct else 'red'
            symbol = '✅' if correct else '❌'
            axes[row, col].set_title(
                f"{symbol} True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)",
                color=color, fontsize=10, fontweight='bold'
            )
        else:
            axes[row, col].set_title(f"Frame {frame_idx}", fontsize=9)

plt.tight_layout()
plt.show()

# ## 14. Inference Pipeline
# 
# To predict on new videos, we need to reload MobileNetV2 for feature extraction.


def predict_violence(video_path, lstm_model, class_names=CLASS_NAMES,
                     max_frames=MAX_FRAMES, img_size=(IMG_HEIGHT, IMG_WIDTH)):
    """
    Predict whether a video contains violence.
    Loads MobileNetV2 temporarily for feature extraction.
    """
    # Extract frames
    frames = extract_frames(video_path, max_frames, img_size)
    if frames is None:
        return {'error': 'Could not read video'}

    # Load feature extractor
    fe = MobileNetV2(weights='imagenet', include_top=False,
                     input_shape=(img_size[0], img_size[1], 3), pooling='avg')
    fe.trainable = False

    # Extract features
    features = fe.predict(frames, verbose=0, batch_size=max_frames)
    features = np.expand_dims(features, axis=0)  # (1, frames, 1280)

    # Predict
    proba = lstm_model.predict(features, verbose=0)[0]
    pred_class = np.argmax(proba)

    del frames, features, fe
    gc.collect()

    result = {
        'prediction': class_names[pred_class],
        'confidence': float(proba[pred_class]) * 100,
        'probabilities': {
            class_names[i]: float(proba[i]) * 100
            for i in range(len(class_names))
        }
    }

    print(f"🎬 Video: {os.path.basename(video_path)}")
    print(f"   Prediction:  {result['prediction']}")
    print(f"   Confidence:  {result['confidence']:.2f}%")
    for cls, prob in result['probabilities'].items():
        bar = '█' * int(prob / 5) + '░' * (20 - int(prob / 5))
        print(f"      {cls}: {bar} {prob:.2f}%")

    return result

# Demo
test_video = random.choice(all_paths)
print("=" * 50)
result = predict_violence(test_video, best_model)
print("=" * 50)

# ## 15. Save & Download Model


import json

# Save as .keras
best_model.save('violence_detection_model.keras')
print("✅ Saved: violence_detection_model.keras")

# Save as .h5
best_model.save('violence_detection_model.h5')
print("✅ Saved: violence_detection_model.h5")

# Save metadata
metadata = {
    'model_name': 'Violence Detection CNN-LSTM',
    'dataset': 'Real Life Violence Situations Dataset',
    'classes': CLASS_NAMES,
    'input_shape': {'frames': MAX_FRAMES, 'feature_dim': 1280},
    'cnn_backbone': 'MobileNetV2 (frozen, pre-extracted features)',
    'classifier': 'LSTM(128) → LSTM(64) → Dense(128) → Dense(64) → Dense(2)',
    'test_accuracy': float(test_accuracy),
    'test_loss': float(test_loss),
    'auc_score': float(auc_score),
    'preprocessing': f'Frames resized to {IMG_HEIGHT}x{IMG_WIDTH}, normalized [0,1], MobileNetV2 features extracted',
    'total_videos_used': len(all_paths),
    'note': 'This model expects MobileNetV2 pre-extracted features as input, not raw frames. Use predict_violence() function for end-to-end inference.'
}

with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print("✅ Saved: model_metadata.json")

print(f"\n📊 Final Model Performance:")
print(f"   Test Accuracy: {test_accuracy*100:.2f}%")
print(f"   AUC Score:     {auc_score:.4f}")

# Download model files
from google.colab import files

print("📥 Downloading model files...\n")

files.download('violence_detection_model.keras')
print("✅ Downloaded: violence_detection_model.keras")

files.download('violence_detection_model.h5')
print("✅ Downloaded: violence_detection_model.h5")

files.download('model_metadata.json')
print("✅ Downloaded: model_metadata.json")

print("\n🎉 All files downloaded successfully!")

# ## 16. Summary
# 
# | Metric | Value |
# |--------|-------|
# | Architecture | MobileNetV2 (frozen) + LSTM |
# | Input | 10 frames × 1280-dim features |
# | Classes | NonViolence, Violence |
# | Total Videos | 2000 |
# | Training Time | ~2 minutes |
# | Total Pipeline | ~20 minutes |
# 
# ### Speed Comparison:
# | Approach | Time | Colab Free |
# |----------|------|------------|
# | ❌ End-to-end CNN-LSTM training | 5+ hours | **Times out** |
# | ✅ Pre-extract features + LSTM (this notebook) | ~20 min | **Works!** |
# 
# ### How to Use:


from tensorflow import keras
from google.colab import files
import os

# 1. Load the trained model
model = keras.models.load_model('violence_detection_model.keras')

# 2. Upload your own video
print("📁 Please select a video file from your computer:")
uploaded = files.upload()

if uploaded:
    # Get the filename of the uploaded video
    video_path = list(uploaded.keys())[0]
    print(f"\n✅ Successfully uploaded: {video_path}")

    # 3. Run end-to-end inference
    # This function handles frame extraction, CNN feature extraction, and LSTM prediction
    print("\n🧠 Analyzing video... Please wait.")
    result = predict_violence(video_path, model)
else:
    print("❌ No file selected.")