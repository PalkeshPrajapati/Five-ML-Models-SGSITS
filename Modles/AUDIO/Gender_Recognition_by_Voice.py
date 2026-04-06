# Generated from: Gender_Recognition_by_Voice.ipynb
# Converted at: 2026-03-14T11:14:07.853Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# # 🎙️ Gender Recognition by Voice
# 
# This notebook builds a **deep learning model** to classify gender (Male / Female) from voice audio recordings using the [Gender Recognition by Voice (Original)](https://www.kaggle.com/datasets/murtadhanajim/gender-recognition-by-voiceoriginal) dataset from Kaggle.
# 
# ### Pipeline Overview
# 1. **Setup & Data Download** — Install dependencies and download the dataset from Kaggle
# 2. **Data Exploration** — Examine file counts, durations, and class distribution
# 3. **Feature Extraction** — Extract Mel-spectrogram features using `librosa`
# 4. **Model Building** — Build a CNN model with TensorFlow/Keras
# 5. **Training & Evaluation** — Train the model and evaluate performance
# 6. **Download Model** — Save and download the trained model


# ---
# ## 1. Setup & Install Dependencies


# Install required libraries
!pip install -q kagglehub librosa soundfile

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
import soundfile as sf
import hashlib
import warnings
import random
from collections import Counter
from tqdm import tqdm

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

warnings.filterwarnings('ignore')
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")

# ---
# ## 2. Download Dataset from Kaggle


import kagglehub

# Download the dataset
dataset_path = kagglehub.dataset_download("murtadhanajim/gender-recognition-by-voiceoriginal")
print(f"Dataset downloaded to: {dataset_path}")

# Explore the dataset directory structure
for root, dirs, files in os.walk(dataset_path):
    level = root.replace(dataset_path, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    if level < 2:
        sub_indent = ' ' * 2 * (level + 1)
        file_count = len(files)
        if file_count > 5:
            for f in files[:3]:
                print(f"{sub_indent}{f}")
            print(f"{sub_indent}... and {file_count - 3} more files")
        else:
            for f in files:
                print(f"{sub_indent}{f}")

# Identify the Male and Female directories
# Adjust these paths based on the actual directory structure shown above
all_dirs = []
for root, dirs, files in os.walk(dataset_path):
    for d in dirs:
        all_dirs.append(os.path.join(root, d))

print("All subdirectories found:")
for d in all_dirs:
    file_count = len([f for f in os.listdir(d) if f.endswith('.wav')])
    print(f"  {d} -> {file_count} .wav files")

# Build file list with labels
file_paths = []
labels = []

for root, dirs, files in os.walk(dataset_path):
    folder_name = os.path.basename(root).lower()
    if 'female' in folder_name:
        label = 'female'
    elif 'male' in folder_name:
        label = 'male'
    else:
        continue

    for f in files:
        if f.lower().endswith('.wav'):
            file_paths.append(os.path.join(root, f))
            labels.append(label)

df = pd.DataFrame({'file_path': file_paths, 'label': labels})
print(f"Total audio files found: {len(df)}")
print(f"\nClass distribution:")
print(df['label'].value_counts())

# ---
# ## 3. Remove Duplicates
# 
# The dataset description mentions ~1,000 duplicate files. We'll remove them using file hashing.


def get_file_hash(filepath):
    """Compute MD5 hash of a file to identify duplicates."""
    hasher = hashlib.md5()
    try:
        with open(filepath, 'rb') as f:
            buf = f.read()
            hasher.update(buf)
        return hasher.hexdigest()
    except:
        return None

print("Computing file hashes to detect duplicates...")
df['file_hash'] = [get_file_hash(fp) for fp in tqdm(df['file_path'], desc='Hashing')]

# Remove rows with failed hashing
df = df.dropna(subset=['file_hash'])

duplicates_count = df.duplicated(subset='file_hash').sum()
print(f"\nDuplicate files found: {duplicates_count}")

# Keep only unique files
df = df.drop_duplicates(subset='file_hash').reset_index(drop=True)
print(f"Files after removing duplicates: {len(df)}")
print(f"\nClass distribution after dedup:")
print(df['label'].value_counts())

# ---
# ## 4. Data Exploration


# Visualize class distribution
fig, ax = plt.subplots(figsize=(6, 4))
colors = ['#FF6B6B', '#4ECDC4']
df['label'].value_counts().plot(kind='bar', color=colors, edgecolor='black', ax=ax)
ax.set_title('Class Distribution (Male vs Female)', fontsize=14, fontweight='bold')
ax.set_xlabel('Gender', fontsize=12)
ax.set_ylabel('Number of Samples', fontsize=12)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for i, v in enumerate(df['label'].value_counts()):
    ax.text(i, v + 50, str(v), ha='center', fontweight='bold', fontsize=11)
plt.tight_layout()
plt.show()

# Analyze audio durations (sample a subset for speed)
sample_size = min(500, len(df))
sample_df = df.sample(n=sample_size, random_state=42)

durations = []
for fp in tqdm(sample_df['file_path'], desc='Checking durations'):
    try:
        y, sr = librosa.load(fp, sr=None, duration=10)
        durations.append(len(y) / sr)
    except:
        durations.append(None)

sample_df = sample_df.copy()
sample_df['duration'] = durations
sample_df = sample_df.dropna(subset=['duration'])

print(f"\nDuration Statistics (seconds):")
print(sample_df['duration'].describe())

fig, ax = plt.subplots(figsize=(8, 4))
for label, color in zip(['male', 'female'], colors):
    subset = sample_df[sample_df['label'] == label]
    ax.hist(subset['duration'], bins=30, alpha=0.7, label=label.capitalize(), color=color, edgecolor='black')
ax.set_title('Audio Duration Distribution', fontsize=14, fontweight='bold')
ax.set_xlabel('Duration (seconds)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.legend()
plt.tight_layout()
plt.show()

# Visualize sample waveforms and spectrograms
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

for idx, label in enumerate(['male', 'female']):
    sample_file = df[df['label'] == label]['file_path'].iloc[0]
    y, sr = librosa.load(sample_file, sr=22050, duration=5)

    # Waveform
    librosa.display.waveshow(y, sr=sr, ax=axes[0][idx], color=colors[idx])
    axes[0][idx].set_title(f'{label.capitalize()} - Waveform', fontsize=12, fontweight='bold')

    # Mel-spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', ax=axes[1][idx])
    axes[1][idx].set_title(f'{label.capitalize()} - Mel Spectrogram', fontsize=12, fontweight='bold')

fig.colorbar(img, ax=axes[1], format='%+2.0f dB')
plt.suptitle('Sample Audio Visualizations', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ---
# ## 5. Feature Extraction (Mel Spectrograms)
# 
# We extract **Mel-spectrogram** features from each audio file. These 2D representations are ideal inputs for a CNN.


# Feature extraction parameters
SAMPLE_RATE = 22050
DURATION = 3          # seconds — standardize all clips to 3s
N_MELS = 128          # number of Mel bands
HOP_LENGTH = 512
N_FFT = 2048
MAX_LEN = int(np.ceil(SAMPLE_RATE * DURATION / HOP_LENGTH))  # time steps

print(f"Target spectrogram shape: ({N_MELS}, {MAX_LEN})")

def extract_mel_spectrogram(file_path, sr=SAMPLE_RATE, duration=DURATION,
                             n_mels=N_MELS, hop_length=HOP_LENGTH, n_fft=N_FFT,
                             max_len=MAX_LEN):
    """
    Load an audio file and extract its Mel spectrogram.
    - Pads or truncates to a fixed length.
    - Returns log-scaled Mel spectrogram.
    """
    try:
        # Load audio
        y, _ = librosa.load(file_path, sr=sr, duration=duration)

        # Pad if shorter than expected
        target_length = sr * duration
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)), mode='constant')
        else:
            y = y[:target_length]

        # Extract Mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=n_mels, hop_length=hop_length, n_fft=n_fft
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Ensure consistent time dimension
        if mel_spec_db.shape[1] < max_len:
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, max_len - mel_spec_db.shape[1])))
        else:
            mel_spec_db = mel_spec_db[:, :max_len]

        return mel_spec_db
    except Exception as e:
        return None

# Extract features for all files
print("Extracting Mel spectrograms from all audio files...")
print("This may take several minutes depending on dataset size.\n")

features = []
valid_labels = []
failed_files = 0

for idx, row in tqdm(df.iterrows(), total=len(df), desc='Extracting features'):
    mel = extract_mel_spectrogram(row['file_path'])
    if mel is not None:
        features.append(mel)
        valid_labels.append(row['label'])
    else:
        failed_files += 1

print(f"\nSuccessfully extracted: {len(features)} features")
print(f"Failed files: {failed_files}")

# Convert to numpy arrays
X = np.array(features)
X = X[..., np.newaxis]  # Add channel dimension -> (samples, n_mels, time_steps, 1)

# Encode labels: female=0, male=1
label_map = {'female': 0, 'male': 1}
y = np.array([label_map[l] for l in valid_labels])

print(f"\nFeature array shape: {X.shape}")
print(f"Labels array shape: {y.shape}")
print(f"Label distribution: {Counter(valid_labels)}")

# ---
# ## 6. Data Splitting & Normalization


# Split into train, validation, and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

print(f"Training set:   {X_train.shape[0]} samples")
print(f"Validation set: {X_val.shape[0]} samples")
print(f"Test set:       {X_test.shape[0]} samples")

# Normalize features (per-channel, based on training set statistics)
train_mean = X_train.mean()
train_std = X_train.std()

X_train = (X_train - train_mean) / (train_std + 1e-8)
X_val = (X_val - train_mean) / (train_std + 1e-8)
X_test = (X_test - train_mean) / (train_std + 1e-8)

print(f"Normalization — Mean: {train_mean:.4f}, Std: {train_std:.4f}")

# ---
# ## 7. Build the CNN Model


def build_model(input_shape):
    """
    Build a CNN model for binary audio classification.
    Architecture: 4 Conv blocks + Global Average Pooling + Dense layers
    """
    model = keras.Sequential([
        # Input
        layers.Input(shape=input_shape),

        # Conv Block 1
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Conv Block 2
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Conv Block 3
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Conv Block 4
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Classification Head
        layers.GlobalAveragePooling2D(),
        layers.Dense(128),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')  # Binary classification
    ])

    return model

input_shape = X_train.shape[1:]  # (n_mels, time_steps, 1)
model = build_model(input_shape)
model.summary()

# Compile the model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ---
# ## 8. Handle Class Imbalance
# 
# Since the dataset has more male samples than female, we use class weights to balance training.


from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class weights: {class_weight_dict}")
print(f"  0 (female): {class_weight_dict[0]:.4f}")
print(f"  1 (male):   {class_weight_dict[1]:.4f}")

# ---
# ## 9. Train the Model


# Define callbacks
EPOCHS = 30
BATCH_SIZE = 32

model_callbacks = [
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# Train the model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weight_dict,
    callbacks=model_callbacks,
    verbose=1
)

# ---
# ## 10. Training History Visualization


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2, color='#4ECDC4')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2, color='#FF6B6B')
axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2, color='#4ECDC4')
axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2, color='#FF6B6B')
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.suptitle('Training History', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ---
# ## 11. Evaluate on Test Set


# Evaluate on test set
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n{'='*40}")
print(f"  Test Loss:     {test_loss:.4f}")
print(f"  Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"{'='*40}")

# Predictions and Classification Report
y_pred_proba = model.predict(X_test)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

print("\nClassification Report:")
print("=" * 50)
print(classification_report(y_test, y_pred, target_names=['Female', 'Male']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Female', 'Male'])
disp.plot(cmap='Blues', ax=ax, values_format='d')
ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Print per-class accuracy
for i, label_name in enumerate(['Female', 'Male']):
    correct = cm[i, i]
    total = cm[i].sum()
    print(f"{label_name}: {correct}/{total} correct ({correct/total*100:.1f}%)")

# ---
# ## 12. Inference Pipeline — Predict on New Audio


def predict_gender(audio_path, model, train_mean, train_std):
    """
    Predict gender from a single audio file.

    Args:
        audio_path: Path to a .wav audio file
        model: Trained Keras model
        train_mean: Mean used for normalization during training
        train_std: Std used for normalization during training

    Returns:
        Predicted label and confidence
    """
    # Extract mel spectrogram
    mel = extract_mel_spectrogram(audio_path)
    if mel is None:
        return "Error: Could not process audio file", 0.0

    # Normalize
    mel = (mel - train_mean) / (train_std + 1e-8)

    # Reshape for model input
    mel = mel[np.newaxis, ..., np.newaxis]  # (1, n_mels, time_steps, 1)

    # Predict
    prob = model.predict(mel, verbose=0)[0][0]
    label = 'Male' if prob > 0.5 else 'Female'
    confidence = prob if prob > 0.5 else 1 - prob

    return label, confidence

# Test on a few random samples from the test set
print("\n🎙️ Sample Predictions:\n")
test_indices = np.random.choice(len(df), size=5, replace=False)
for i in test_indices:
    fp = df.iloc[i]['file_path']
    true_label = df.iloc[i]['label'].capitalize()
    pred_label, conf = predict_gender(fp, model, train_mean, train_std)
    status = '✅' if pred_label == true_label else '❌'
    print(f"  {status} File: {os.path.basename(fp)}")
    print(f"     True: {true_label} | Predicted: {pred_label} | Confidence: {conf:.2%}\n")

# ---
# ## 13. Save & Download the Model


# Save the model in multiple formats
import json

# 1. Save as Keras (.keras) format
model.save('gender_recognition_voice_model.keras')
print("✅ Model saved: gender_recognition_voice_model.keras")

# 2. Save as H5 format (legacy compatibility)
model.save('gender_recognition_voice_model.h5')
print("✅ Model saved: gender_recognition_voice_model.h5")

# 3. Save normalization parameters (needed for inference)
norm_params = {
    'train_mean': float(train_mean),
    'train_std': float(train_std),
    'sample_rate': SAMPLE_RATE,
    'duration': DURATION,
    'n_mels': N_MELS,
    'hop_length': HOP_LENGTH,
    'n_fft': N_FFT,
    'max_len': MAX_LEN,
    'label_map': label_map,
    'test_accuracy': float(test_accuracy)
}

with open('model_config.json', 'w') as f:
    json.dump(norm_params, f, indent=2)
print("✅ Config saved: model_config.json")

# Show file sizes
for fname in ['gender_recognition_voice_model.keras', 'gender_recognition_voice_model.h5', 'model_config.json']:
    size_mb = os.path.getsize(fname) / (1024 * 1024)
    print(f"   📦 {fname}: {size_mb:.2f} MB")

# Create a ZIP file with all model artifacts
import zipfile

zip_filename = 'gender_recognition_model.zip'
with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
    zipf.write('gender_recognition_voice_model.keras')
    zipf.write('gender_recognition_voice_model.h5')
    zipf.write('model_config.json')

zip_size = os.path.getsize(zip_filename) / (1024 * 1024)
print(f"\n📦 ZIP file created: {zip_filename} ({zip_size:.2f} MB)")

# Download the model files
from google.colab import files

print("📥 Starting download...")
files.download(zip_filename)
print("\n✅ Download complete! The ZIP contains:")
print("   - gender_recognition_voice_model.keras (Keras format)")
print("   - gender_recognition_voice_model.h5 (H5 format)")
print("   - model_config.json (normalization params & config)")

# ---
# ## 📋 Summary
# 
# | Item | Details |
# |---|---|
# | **Dataset** | Gender Recognition by Voice (Original) |
# | **Classes** | Male, Female |
# | **Features** | Mel Spectrograms (128 bands) |
# | **Model** | CNN (4 Conv blocks + GAP + Dense) |
# | **Loss** | Binary Cross-Entropy |
# | **Optimizer** | Adam (with ReduceLROnPlateau) |
# | **Class Balancing** | Class weights |
# | **Output Files** | `.keras`, `.h5`, `model_config.json` |