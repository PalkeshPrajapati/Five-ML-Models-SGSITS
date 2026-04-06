# Generated from: English_Poem_Classification.ipynb
# Converted at: 2026-03-14T11:14:43.203Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# # 🎭 English Poem Emotion Classification using BERT
# 
# This notebook builds an **emotion classification model** for English poems using the [English Poem Dataset](https://www.kaggle.com/datasets/abdelrahmanekhaldi/english-poem-dataset) from Kaggle.
# 
# **Dataset**: Poems from The Poetry Foundation, annotated with emotion-based genres.
# 
# **Pipeline**:
# 1. 📥 Download & Load Dataset
# 2. 🔍 Exploratory Data Analysis (EDA)
# 3. 🧹 Text Preprocessing
# 4. 🤖 BERT Fine-Tuning for Classification
# 5. 📊 Evaluation & Metrics
# 6. 🚀 Inference Pipeline
# 
# ---
# **⚡ Make sure GPU is enabled**: `Runtime → Change runtime type → T4 GPU`


# ## 1. 📥 Install Dependencies & Download Dataset


# Install required libraries
!pip install -q kagglehub transformers datasets accelerate scikit-learn matplotlib seaborn wordcloud

# Download dataset using kagglehub
import kagglehub

path = kagglehub.dataset_download("abdelrahmanekhaldi/english-poem-dataset")
print(f"Dataset downloaded to: {path}")

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# Find and load CSV file
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
print(f"Files found: {csv_files}")

df = pd.read_csv(os.path.join(path, csv_files[0]))
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
df.head()

# ## 2. 🔍 Exploratory Data Analysis (EDA)


# Basic info
print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"Total poems: {len(df)}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nDuplicate rows: {df.duplicated().sum()}")
print(f"\nGenre distribution:\n{df['Genre'].value_counts()}")

# Visualize genre distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart
genre_counts = df['Genre'].value_counts()
colors = sns.color_palette('viridis', len(genre_counts))
genre_counts.plot(kind='bar', ax=axes[0], color=colors, edgecolor='black')
axes[0].set_title('Genre Distribution (Bar Chart)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Genre')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=45)

# Pie chart
genre_counts.plot(kind='pie', ax=axes[1], autopct='%1.1f%%', colors=colors, startangle=90)
axes[1].set_title('Genre Distribution (Pie Chart)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
plt.show()

# Poem length analysis
df['poem_length'] = df['Poem'].astype(str).apply(len)
df['word_count'] = df['Poem'].astype(str).apply(lambda x: len(x.split()))

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Character length distribution
axes[0].hist(df['poem_length'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
axes[0].set_title('Poem Length Distribution (Characters)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Character Count')
axes[0].set_ylabel('Frequency')
axes[0].axvline(df['poem_length'].median(), color='red', linestyle='--', label=f"Median: {df['poem_length'].median():.0f}")
axes[0].legend()

# Word count distribution
axes[1].hist(df['word_count'], bins=50, color='coral', edgecolor='black', alpha=0.7)
axes[1].set_title('Poem Length Distribution (Words)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Word Count')
axes[1].set_ylabel('Frequency')
axes[1].axvline(df['word_count'].median(), color='red', linestyle='--', label=f"Median: {df['word_count'].median():.0f}")
axes[1].legend()

plt.tight_layout()
plt.show()

print(f"Average word count: {df['word_count'].mean():.0f}")
print(f"Median word count: {df['word_count'].median():.0f}")
print(f"Max word count: {df['word_count'].max()}")

# Word cloud for each genre (top 4)
top_genres = df['Genre'].value_counts().head(4).index.tolist()
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

for idx, genre in enumerate(top_genres):
    ax = axes[idx // 2][idx % 2]
    text = ' '.join(df[df['Genre'] == genre]['Poem'].astype(str).tolist())
    wc = WordCloud(width=800, height=400, background_color='white',
                   colormap='viridis', max_words=100).generate(text)
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(f'Word Cloud: {genre}', fontsize=14, fontweight='bold')
    ax.axis('off')

plt.suptitle('Word Clouds by Genre', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# Top poets
top_poets = df['Poet'].value_counts().head(15)
plt.figure(figsize=(12, 5))
top_poets.plot(kind='barh', color=sns.color_palette('magma', len(top_poets)), edgecolor='black')
plt.title('Top 15 Poets by Number of Poems', fontsize=14, fontweight='bold')
plt.xlabel('Number of Poems')
plt.ylabel('Poet')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# ## 3. 🧹 Data Preprocessing


import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Drop duplicates and missing values
df_clean = df.dropna(subset=['Poem', 'Genre']).drop_duplicates(subset=['Poem']).copy()
print(f"Dataset after cleaning: {len(df_clean)} poems")

# Filter out rare genres (less than 10 samples)
genre_counts = df_clean['Genre'].value_counts()
valid_genres = genre_counts[genre_counts >= 10].index
df_clean = df_clean[df_clean['Genre'].isin(valid_genres)].copy()
print(f"Dataset after filtering rare genres: {len(df_clean)} poems")
print(f"Number of genres: {df_clean['Genre'].nunique()}")
print(f"Genres: {list(df_clean['Genre'].unique())}")

# Text cleaning function
def clean_text(text):
    """Clean poem text for model input."""
    text = str(text)
    text = re.sub(r'http\S+|www\S+', '', text)        # Remove URLs
    text = re.sub(r'\s+', ' ', text).strip()           # Normalize whitespace
    return text

df_clean['clean_poem'] = df_clean['Poem'].apply(clean_text)

# Encode labels
label_encoder = LabelEncoder()
df_clean['label'] = label_encoder.fit_transform(df_clean['Genre'])

num_labels = len(label_encoder.classes_)
print(f"\nLabel mapping:")
for i, label in enumerate(label_encoder.classes_):
    count = (df_clean['label'] == i).sum()
    print(f"  {i}: {label} ({count} samples)")

# Train/Validation/Test split (70/15/15)
train_df, temp_df = train_test_split(
    df_clean, test_size=0.3, random_state=42, stratify=df_clean['label']
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, random_state=42, stratify=temp_df['label']
)

print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")
print(f"\nTrain genre distribution:")
print(train_df['Genre'].value_counts())

# ## 4. 🤖 BERT Model — Fine-Tuning for Poem Classification


import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW # Corrected import path for AdamW
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm.auto import tqdm

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Hyperparameters
MODEL_NAME = 'bert-base-uncased'
MAX_LEN = 256        # Max token length (poems can be long, we truncate)
BATCH_SIZE = 16
EPOCHS = 4
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1

# Custom Dataset class
class PoemDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts.tolist()
        self.labels = labels.tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# Initialize tokenizer and create dataloaders
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

train_dataset = PoemDataset(train_df['clean_poem'].values, train_df['label'].values, tokenizer, MAX_LEN)
val_dataset = PoemDataset(val_df['clean_poem'].values, val_df['label'].values, tokenizer, MAX_LEN)
test_dataset = PoemDataset(test_df['clean_poem'].values, test_df['label'].values, tokenizer, MAX_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Test batches: {len(test_loader)}")

# Load pre-trained BERT model
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    output_attentions=False,
    output_hidden_states=False
)
model.to(device)

# Optimizer and scheduler
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, eps=1e-8, weight_decay=0.01)

total_steps = len(train_loader) * EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

print(f"Total training steps: {total_steps}")
print(f"Warmup steps: {warmup_steps}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Training and evaluation functions
def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    progress_bar = tqdm(dataloader, desc='Training', leave=False)
    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        logits = outputs.logits

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        progress_bar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{correct/total:.4f}'})

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy


def eval_epoch(model, dataloader, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating', leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)

# ===== TRAINING LOOP =====
print("🚀 Starting Training...")
print("=" * 60)

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_val_acc = 0
best_model_state = None

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print("-" * 40)

    # Train
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device)

    # Validate
    val_loss, val_acc, _, _ = eval_epoch(model, val_loader, device)

    # Save history
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_state = model.state_dict().copy()
        print(f"  ✅ New best model saved! (Val Acc: {val_acc:.4f})")

print(f"\n{'=' * 60}")
print(f"🏆 Best Validation Accuracy: {best_val_acc:.4f}")

# Plot training history
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss plot
axes[0].plot(range(1, EPOCHS+1), history['train_loss'], 'bo-', label='Train Loss', linewidth=2)
axes[0].plot(range(1, EPOCHS+1), history['val_loss'], 'ro-', label='Val Loss', linewidth=2)
axes[0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Accuracy plot
axes[1].plot(range(1, EPOCHS+1), history['train_acc'], 'bo-', label='Train Acc', linewidth=2)
axes[1].plot(range(1, EPOCHS+1), history['val_acc'], 'ro-', label='Val Acc', linewidth=2)
axes[1].set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ## 5. 📊 Evaluation on Test Set


# Load best model and evaluate on test set
model.load_state_dict(best_model_state)
test_loss, test_acc, test_preds, test_labels = eval_epoch(model, test_loader, device)

print(f"\n{'=' * 60}")
print(f"📊 TEST SET RESULTS")
print(f"{'=' * 60}")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"\n📋 Classification Report:\n")
print(classification_report(
    test_labels, test_preds,
    target_names=label_encoder.classes_
))

# Confusion Matrix
cm = confusion_matrix(test_labels, test_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.title('Confusion Matrix — Test Set', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# Per-class accuracy visualization
from sklearn.metrics import precision_recall_fscore_support

precision, recall, f1, support = precision_recall_fscore_support(
    test_labels, test_preds, average=None
)

metrics_df = pd.DataFrame({
    'Genre': label_encoder.classes_,
    'Precision': precision,
    'Recall': recall,
    'F1-Score': f1,
    'Support': support
}).sort_values('F1-Score', ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
y_pos = range(len(metrics_df))
bars = ax.barh(y_pos, metrics_df['F1-Score'], color=sns.color_palette('coolwarm', len(metrics_df)), edgecolor='black')
ax.set_yticks(y_pos)
ax.set_yticklabels(metrics_df['Genre'])
ax.set_xlabel('F1-Score')
ax.set_title('Per-Genre F1-Score', fontsize=14, fontweight='bold')
ax.set_xlim(0, 1)

# Add value labels
for bar, val in zip(bars, metrics_df['F1-Score']):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=10)

plt.tight_layout()
plt.show()

# ## 6. 🚀 Inference Pipeline — Classify New Poems


def predict_poem_genre(poem_text, model, tokenizer, label_encoder, device, max_len=256):
    """
    Predict the emotion/genre of a given poem.

    Args:
        poem_text (str): The poem text to classify.
        model: Trained BERT model.
        tokenizer: BERT tokenizer.
        label_encoder: Fitted LabelEncoder.
        device: torch device.
        max_len (int): Max token length.

    Returns:
        dict: Predicted genre and confidence scores.
    """
    model.eval()
    cleaned = clean_text(poem_text)

    encoding = tokenizer(
        cleaned,
        add_special_tokens=True,
        max_length=max_len,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    predicted_idx = np.argmax(probs)
    predicted_genre = label_encoder.inverse_transform([predicted_idx])[0]

    # Build confidence dict
    confidence = {label_encoder.inverse_transform([i])[0]: float(probs[i])
                  for i in range(len(probs))}
    confidence = dict(sorted(confidence.items(), key=lambda x: x[1], reverse=True))

    return {
        'predicted_genre': predicted_genre,
        'confidence': float(probs[predicted_idx]),
        'all_scores': confidence
    }

# Example predictions
sample_poems = [
    """The sun sets low behind the hill,
    A golden light, the world grows still.
    The birds have ceased their evening song,
    And shadows stretch, both deep and long.""",

    """My heart is heavy, tears won't cease,
    A broken soul that finds no peace.
    The memories haunt like ghosts at night,
    And darkness swallows all the light.""",

    """Dance with me under the stars tonight,
    Your laughter fills my heart with delight.
    Every moment with you feels so right,
    Love shines through even the darkest night."""
]

print("🎭 POEM GENRE PREDICTIONS")
print("=" * 60)

for i, poem in enumerate(sample_poems, 1):
    result = predict_poem_genre(poem, model, tokenizer, label_encoder, device)
    print(f"\n📝 Poem {i} (first 80 chars): \"{poem[:80].strip()}...\"")
    print(f"   🏷️  Predicted Genre: {result['predicted_genre']}")
    print(f"   📊 Confidence: {result['confidence']:.4f}")
    print(f"   Top 3 scores:")
    for genre, score in list(result['all_scores'].items())[:3]:
        bar = '█' * int(score * 30)
        print(f"      {genre:20s} {bar} {score:.4f}")

# ## 7. 💾 Save & Load Model


import pickle

# Save model, tokenizer, and label encoder
SAVE_DIR = '/content/poem_classifier'
os.makedirs(SAVE_DIR, exist_ok=True)

model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

with open(os.path.join(SAVE_DIR, 'label_encoder.pkl'), 'wb') as f:
    pickle.dump(label_encoder, f)

print(f"✅ Model saved to {SAVE_DIR}")
print(f"Files: {os.listdir(SAVE_DIR)}")

# How to load the saved model later
# Uncomment the code below to test loading

from transformers import BertTokenizer, BertForSequenceClassification
import pickle

LOAD_DIR = '/content/poem_classifier'

loaded_model = BertForSequenceClassification.from_pretrained(LOAD_DIR)
loaded_tokenizer = BertTokenizer.from_pretrained(LOAD_DIR)

with open(os.path.join(LOAD_DIR, 'label_encoder.pkl'), 'rb') as f:
    loaded_le = pickle.load(f)

loaded_model.to(device)
result = predict_poem_genre("I am very happy", loaded_model, loaded_tokenizer, loaded_le, device)
print(result)

# ## 📌 Summary
# 
# | Component | Details |
# |-----------|----------|
# | **Dataset** | English Poem Dataset (Poetry Foundation) |
# | **Task** | Multi-class emotion/genre classification |
# | **Model** | BERT-base-uncased (fine-tuned) |
# | **Max Length** | 256 tokens |
# | **Epochs** | 4 |
# | **Optimizer** | AdamW (lr=2e-5, weight_decay=0.01) |
# | **Scheduler** | Linear warmup (10%) + linear decay |
# | **Split** | 70% train / 15% val / 15% test |
# 
# ### 🔧 Tips for Improvement
# - **Increase `MAX_LEN`** to 512 if you have enough GPU memory (captures more poem text)
# - **Try `distilbert-base-uncased`** for faster training with slightly lower accuracy
# - **Data augmentation**: Back-translation or synonym replacement
# - **Class imbalance**: Use weighted loss or oversampling for underrepresented genres
# - **Ensemble**: Combine predictions from multiple fine-tuned models