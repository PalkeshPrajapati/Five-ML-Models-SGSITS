# Generated from: Human_Face_Emotions_Classification.ipynb
# Converted at: 2026-03-14T11:14:22.035Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# # 🎭 Human Face Emotions Classification
# 
# **Dataset:** [Human Face Emotions](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions)  
# **Classes:** Angry, Fear, Happy, Sad, Surprised  
# **Task:** Multi-class Image Classification using CNN  
# 
# ---


# ## 1. Setup & Install Dependencies


# Install kagglehub for dataset download
!pip install -q kagglehub

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")

# ## 2. Download Dataset from Kaggle


import kagglehub

# Download the dataset
dataset_path = kagglehub.dataset_download("samithsachidanandan/human-face-emotions")
print(f"Dataset downloaded to: {dataset_path}")

# Explore the dataset structure
for root, dirs, files in os.walk(dataset_path):
    level = root.replace(dataset_path, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    if level < 2:
        subindent = ' ' * 2 * (level + 1)
        file_count = len(files)
        if file_count > 0:
            print(f"{subindent}({file_count} files)")
        for d in dirs:
            dir_path = os.path.join(root, d)
            num_files = len([f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))])
            print(f"{subindent}{d}/ → {num_files} images")

# Find the actual data directory (look for the folder containing class subfolders)
data_dir = dataset_path

# Auto-detect: walk until we find directories named after emotions
emotion_names = {'angry', 'fear', 'happy', 'sad', 'surprised', 'surprise'}
for root, dirs, files in os.walk(dataset_path):
    lower_dirs = {d.lower() for d in dirs}
    if lower_dirs & emotion_names:
        data_dir = root
        break

print(f"Data directory: {data_dir}")
classes = sorted(os.listdir(data_dir))
classes = [c for c in classes if os.path.isdir(os.path.join(data_dir, c))]
print(f"Classes found: {classes}")

# Count images per class
for cls in classes:
    cls_path = os.path.join(data_dir, cls)
    num_images = len([f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))])
    print(f"  {cls}: {num_images} images")

# ## 3. Visualize Sample Images


fig, axes = plt.subplots(2, 5, figsize=(18, 8))
fig.suptitle('Sample Images from Each Emotion Class', fontsize=16, fontweight='bold')

for idx, cls in enumerate(classes):
    cls_path = os.path.join(data_dir, cls)
    images = os.listdir(cls_path)

    for row in range(2):
        ax = axes[row, idx] if len(classes) == 5 else axes[row, idx % 5]
        img_path = os.path.join(cls_path, images[row])
        try:
            img = plt.imread(img_path)
            ax.imshow(img)
        except:
            from PIL import Image
            img = Image.open(img_path).convert('RGB')
            ax.imshow(np.array(img))
        ax.set_title(cls, fontsize=12, fontweight='bold')
        ax.axis('off')

plt.tight_layout()
plt.show()

# ## 4. Data Preprocessing & Augmentation


# Configuration
IMG_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 25
NUM_CLASSES = len(classes)

print(f"Image Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"Batch Size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print(f"Number of Classes: {NUM_CLASSES}")

# Training data generator with augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    validation_split=0.2  # 80-20 train-validation split
)

# Training set
train_generator = train_datagen.flow_from_directory(
    data_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    seed=42
)

# Validation set (no augmentation, only rescaling)
val_generator = train_datagen.flow_from_directory(
    data_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    seed=42
)

print(f"\nClass Indices: {train_generator.class_indices}")
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")

# ## 5. Build CNN Model


def build_cnn_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    model = models.Sequential([
        # --- Block 1 ---
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # --- Block 2 ---
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # --- Block 3 ---
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.3),

        # --- Block 4 ---
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.3),

        # --- Classifier ---
        layers.Flatten(),
        layers.Dense(512),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model

model = build_cnn_model()
model.summary()

# ## 6. Compile & Train the Model


# Compile
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
my_callbacks = [
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),
    callbacks.ModelCheckpoint(
        'best_face_emotion_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

print("Starting training...")

# Train the model
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=my_callbacks,
    verbose=1
)

# ## 7. Training History Visualization


fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Accuracy
axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend(fontsize=12)
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend(fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ## 8. Evaluate on Validation Set


# Load best model
best_model = keras.models.load_model('best_face_emotion_model.keras')

# Evaluate
val_loss, val_acc = best_model.evaluate(val_generator, verbose=1)
print(f"\n{'='*40}")
print(f"  Validation Loss:     {val_loss:.4f}")
print(f"  Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
print(f"{'='*40}")

# Get predictions
val_generator.reset()
y_pred_probs = best_model.predict(val_generator, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = val_generator.classes

class_names = list(val_generator.class_indices.keys())
print(f"Class Names: {class_names}")

# Classification Report
print("\n" + "="*60)
print("              CLASSIFICATION REPORT")
print("="*60)
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5
)
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.tight_layout()
plt.show()

# ## 9. Sample Predictions Visualization


# Visualize random predictions
val_generator.reset()
images, labels = next(val_generator)

preds = best_model.predict(images, verbose=0)
pred_classes = np.argmax(preds, axis=1)
true_classes = np.argmax(labels, axis=1)

fig, axes = plt.subplots(3, 5, figsize=(20, 12))
fig.suptitle('Sample Predictions (Green = Correct, Red = Wrong)', fontsize=16, fontweight='bold')

indices = np.random.choice(len(images), 15, replace=False)
for i, idx in enumerate(indices):
    ax = axes[i // 5, i % 5]
    ax.imshow(images[idx])

    true_label = class_names[true_classes[idx]]
    pred_label = class_names[pred_classes[idx]]
    confidence = preds[idx][pred_classes[idx]] * 100

    color = 'green' if true_label == pred_label else 'red'
    ax.set_title(f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)",
                 fontsize=10, color=color, fontweight='bold')
    ax.axis('off')

plt.tight_layout()
plt.show()

# ## 10. Save & Download Model


# Save in multiple formats

# 1. Keras format (.keras)
best_model.save('face_emotion_model.keras')
print("✅ Saved: face_emotion_model.keras")

# 2. H5 format (.h5)
best_model.save('face_emotion_model.h5')
print("✅ Saved: face_emotion_model.h5")

# 3. SavedModel format (TF Serving compatible)
best_model.export('face_emotion_savedmodel') # Changed .save to .export
print("✅ Saved: face_emotion_savedmodel/")

# Save class labels for inference
import json
label_map = {v: k for k, v in train_generator.class_indices.items()}
with open('class_labels.json', 'w') as f:
    json.dump(label_map, f, indent=2)
print("✅ Saved: class_labels.json")

print(f"\n📋 Class Label Mapping: {label_map}")

# Zip all model files for easy download
import shutil

# Create a zip of all model artifacts
os.makedirs('face_emotion_models', exist_ok=True)
shutil.copy('face_emotion_model.keras', 'face_emotion_models/')
shutil.copy('face_emotion_model.h5', 'face_emotion_models/')
shutil.copy('class_labels.json', 'face_emotion_models/')
if os.path.exists('face_emotion_savedmodel'):
    shutil.copytree('face_emotion_savedmodel', 'face_emotion_models/face_emotion_savedmodel', dirs_exist_ok=True)

shutil.make_archive('face_emotion_models', 'zip', '.', 'face_emotion_models')
print("✅ Created: face_emotion_models.zip")
print(f"   Size: {os.path.getsize('face_emotion_models.zip') / (1024*1024):.2f} MB")

# Download the model files
from google.colab import files

print("📥 Downloading model files...")

# Download the zip with all models
files.download('face_emotion_models.zip')

# Alternatively, download individual files:
# files.download('face_emotion_model.h5')
# files.download('face_emotion_model.keras')
# files.download('class_labels.json')

# ## 11. Inference on a Single Image (Test)


from tensorflow.keras.preprocessing import image

def predict_emotion(img_path, model, class_names):
    """
    Predict the emotion from a face image.

    Args:
        img_path: Path to the image file
        model: Trained Keras model
        class_names: List of class names

    Returns:
        Predicted class name and confidence scores
    """
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]
    predicted_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions) * 100

    # Display
    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image.load_img(img_path))
    plt.title(f"Predicted: {predicted_class}\nConfidence: {confidence:.1f}%",
              fontsize=12, fontweight='bold')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    colors = ['#FF6B6B' if c != predicted_class else '#4ECDC4' for c in class_names]
    bars = plt.barh(class_names, predictions * 100, color=colors)
    plt.xlabel('Confidence (%)', fontsize=11)
    plt.title('Prediction Scores', fontsize=12, fontweight='bold')
    plt.xlim(0, 100)

    for bar, score in zip(bars, predictions * 100):
        plt.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                 f'{score:.1f}%', va='center', fontsize=10)

    plt.tight_layout()
    plt.show()

    return predicted_class, predictions

# Test on a random validation image
test_class = np.random.choice(classes)
test_class_dir = os.path.join(data_dir, test_class)
test_images = os.listdir(test_class_dir)
test_img_path = os.path.join(test_class_dir, np.random.choice(test_images))

print(f"Testing on image from class: {test_class}")
predicted, scores = predict_emotion(test_img_path, best_model, class_names)
print(f"\nTrue Label: {test_class}")
print(f"Predicted:  {predicted}")

# ---
# ### ✅ Done!
# 
# **Model saved in 3 formats:**
# 1. `face_emotion_model.keras` — Native Keras format
# 2. `face_emotion_model.h5` — HDF5 format (backward compatible)
# 3. `face_emotion_savedmodel/` — TensorFlow SavedModel format
# 
# **All files zipped in:** `face_emotion_models.zip` (ready for download)
# 
# ---