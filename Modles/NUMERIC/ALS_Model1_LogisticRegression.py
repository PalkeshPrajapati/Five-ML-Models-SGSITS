# Generated from: ALS_Model1_LogisticRegression.ipynb
# Converted at: 2026-03-14T11:14:32.876Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# # 🧠 ALS Classification using Logistic Regression
# 
# **Dataset:** [Amyotrophic Lateral Sclerosis (ALS)](https://www.kaggle.com/datasets/daniilkrasnoproshin/amyotrophic-lateral-sclerosis-als)
# 
# **Description:** ALS patients classification based on analysis of sustained vowel phonations. The voice database consists of 128 sustained vowel phonations (64 of vowel /a/ and 64 of vowel /i/) from 64 speakers, 31 of which were diagnosed with ALS.
# 
# **Model:** Logistic Regression (Binary Classification)
# 
# ---


# ## 1. Setup & Install Dependencies


# Install kagglehub for dataset download
!pip install -q kagglehub

# ## 2. Download the Dataset from Kaggle


import kagglehub

# Download the ALS dataset
path = kagglehub.dataset_download("daniilkrasnoproshin/amyotrophic-lateral-sclerosis-als")
print("Dataset downloaded to:", path)

import os

# Explore the downloaded files
for root, dirs, files in os.walk(path):
    level = root.replace(path, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    sub_indent = ' ' * 2 * (level + 1)
    for file in files:
        filepath = os.path.join(root, file)
        size = os.path.getsize(filepath)
        print(f"{sub_indent}{file} ({size:,} bytes)")

# ## 3. Load & Explore the Dataset


import pandas as pd
import numpy as np
import glob

# Find CSV files in the downloaded path
csv_files = glob.glob(os.path.join(path, '**', '*.csv'), recursive=True)
print("CSV files found:")
for f in csv_files:
    print(f"  - {f}")

# Load the dataset (use the first CSV found)
df = pd.read_csv(csv_files[0])
print(f"\nDataset shape: {df.shape}")
print(f"Number of samples: {df.shape[0]}")
print(f"Number of features: {df.shape[1]}")

# Display first few rows
df.head(10)

# Dataset info
df.info()

# Statistical summary
df.describe()

# Check for missing values
missing = df.isnull().sum()
print("Missing values per column:")
print(missing[missing > 0] if missing.any() else "No missing values found! ✅")

# Check column names and data types
print("Columns:")
for i, col in enumerate(df.columns):
    print(f"  {i+1}. {col} -> {df[col].dtype}")

# ## 4. Data Visualization (EDA)


import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

# Identify the target column
# The target is likely the last column or a column named 'class', 'label', 'target', 'diagnosis', etc.
target_candidates = [col for col in df.columns if col.lower() in ['class', 'label', 'target', 'diagnosis', 'status', 'als']]

if target_candidates:
    target_col = target_candidates[0]
else:
    # Use the last column as target
    target_col = df.columns[-1]

print(f"Target column: '{target_col}'")
print(f"\nTarget value counts:")
print(df[target_col].value_counts())

# Plot target distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Count plot
colors = ['#2ecc71', '#e74c3c']
df[target_col].value_counts().plot(kind='bar', ax=axes[0], color=colors, edgecolor='black')
axes[0].set_title('Target Class Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Class')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=0)

# Pie chart
df[target_col].value_counts().plot(kind='pie', ax=axes[1], colors=colors,
                                    autopct='%1.1f%%', startangle=90,
                                    explode=[0.05]*df[target_col].nunique())
axes[1].set_title('Target Class Proportion', fontsize=14, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
plt.show()

# Correlation heatmap (for numeric columns)
numeric_cols = df.select_dtypes(include=[np.number]).columns

if len(numeric_cols) <= 20:
    plt.figure(figsize=(14, 10))
    corr_matrix = df[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0,
                fmt='.2f', linewidths=0.5, square=True)
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()
else:
    # If too many features, show top correlated with target
    if target_col in numeric_cols:
        corr_with_target = df[numeric_cols].corr()[target_col].drop(target_col).abs().sort_values(ascending=False)
        top_features = corr_with_target.head(15)
        plt.figure(figsize=(10, 6))
        top_features.plot(kind='barh', color='steelblue', edgecolor='black')
        plt.title(f'Top 15 Features Correlated with "{target_col}"', fontsize=14, fontweight='bold')
        plt.xlabel('Absolute Correlation')
        plt.tight_layout()
        plt.show()

# Distribution of key features by target class
feature_cols = [col for col in numeric_cols if col != target_col]

n_features_to_plot = min(6, len(feature_cols))
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i in range(n_features_to_plot):
    col = feature_cols[i]
    for label in df[target_col].unique():
        subset = df[df[target_col] == label][col].dropna()
        axes[i].hist(subset, bins=20, alpha=0.6, label=f'{target_col}={label}', edgecolor='black')
    axes[i].set_title(col, fontsize=11, fontweight='bold')
    axes[i].legend(fontsize=9)

# Hide unused subplots
for j in range(n_features_to_plot, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Feature Distributions by Target Class', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ## 5. Data Preprocessing


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Separate features and target
X = df.drop(columns=[target_col])
y = df[target_col].copy()

# Encode target if it's categorical
if y.dtype == 'object' or y.dtype.name == 'category':
    le = LabelEncoder()
    y = le.fit_transform(y)
    print(f"Target encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")
else:
    le = None
    print(f"Target is already numeric. Unique values: {sorted(df[target_col].unique())}")

# Handle any non-numeric columns in features
non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric:
    print(f"\nDropping non-numeric feature columns: {non_numeric}")
    X = X.select_dtypes(include=[np.number])

# Handle missing values (if any)
if X.isnull().any().any():
    print(f"\nFilling {X.isnull().sum().sum()} missing values with column median")
    X = X.fillna(X.median())

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Feature columns: {list(X.columns)}")

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")
print(f"\nTraining target distribution:")
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Class {u}: {c} ({c/len(y_train)*100:.1f}%)")

# Feature scaling (StandardScaler)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Feature scaling applied (StandardScaler) ✅")
print(f"\nScaled training data stats:")
print(f"  Mean: {X_train_scaled.mean(axis=0)[:3].round(4)} ...")
print(f"  Std:  {X_train_scaled.std(axis=0)[:3].round(4)} ...")

# ## 6. Model Training - Logistic Regression


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

# Train Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    solver='lbfgs',
    C=1.0,
    class_weight='balanced'  # Handle class imbalance
)

model.fit(X_train_scaled, y_train)
print("Logistic Regression model trained successfully! ✅")
print(f"\nModel parameters:")
print(f"  Solver: {model.solver}")
print(f"  C (regularization): {model.C}")
print(f"  Max iterations: {model.max_iter}")
print(f"  Class weight: {model.class_weight}")

# Cross-validation score (5-fold)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
print(f"5-Fold Cross-Validation Results:")
print(f"  Scores: {cv_scores.round(4)}")
print(f"  Mean Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ## 7. Model Evaluation


from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score
)

# Predictions
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='binary', zero_division=0)
recall = recall_score(y_test, y_pred, average='binary', zero_division=0)
f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print("=" * 50)
print("        MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print(f"  ROC-AUC:   {roc_auc:.4f}")
print("=" * 50)

# Classification Report
print("\nDetailed Classification Report:")
print("-" * 50)
if le is not None:
    print(classification_report(y_test, y_pred, target_names=le.classes_))
else:
    print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
if le is not None:
    labels = le.classes_
else:
    labels = sorted(np.unique(y_test))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=labels, yticklabels=labels,
            linewidths=1, linecolor='black')
plt.xlabel('Predicted Label', fontsize=13)
plt.ylabel('True Label', fontsize=13)
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# Print confusion matrix details
if cm.shape == (2, 2):
    tn, fp, fn, tp = cm.ravel()
    print(f"\nTrue Positives (TP):  {tp}")
    print(f"True Negatives (TN):  {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='#e74c3c', lw=2.5, label=f'Logistic Regression (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random Classifier')
plt.fill_between(fpr, tpr, alpha=0.1, color='#e74c3c')
plt.xlabel('False Positive Rate', fontsize=13)
plt.ylabel('True Positive Rate', fontsize=13)
plt.title('ROC Curve', fontsize=16, fontweight='bold')
plt.legend(loc='lower right', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Feature Importance (Logistic Regression coefficients)
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0],
    'Abs_Coefficient': np.abs(model.coef_[0])
}).sort_values('Abs_Coefficient', ascending=True)

# Plot top features
n_top = min(15, len(coefficients))
top_features = coefficients.tail(n_top)

plt.figure(figsize=(10, 7))
colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in top_features['Coefficient']]
plt.barh(top_features['Feature'], top_features['Coefficient'], color=colors, edgecolor='black')
plt.xlabel('Coefficient Value', fontsize=13)
plt.title(f'Top {n_top} Most Important Features (Logistic Regression)', fontsize=14, fontweight='bold')
plt.axvline(x=0, color='black', linewidth=0.8)
plt.tight_layout()
plt.show()

# ## 8. Save & Download the Model


import joblib

# Save the trained model
model_filename = 'als_logistic_regression_model.pkl'
joblib.dump(model, model_filename)
print(f"Model saved as: {model_filename} ✅")

# Save the scaler (needed for inference)
scaler_filename = 'als_scaler.pkl'
joblib.dump(scaler, scaler_filename)
print(f"Scaler saved as: {scaler_filename} ✅")

# Save label encoder if used
if le is not None:
    le_filename = 'als_label_encoder.pkl'
    joblib.dump(le, le_filename)
    print(f"Label Encoder saved as: {le_filename} ✅")

# Print file sizes
print(f"\nModel file size: {os.path.getsize(model_filename):,} bytes")
print(f"Scaler file size: {os.path.getsize(scaler_filename):,} bytes")

# Download model files (Google Colab)
try:
    from google.colab import files

    print("Downloading model files...")
    files.download(model_filename)
    files.download(scaler_filename)
    if le is not None:
        files.download(le_filename)
    print("\nAll files downloaded successfully! ✅")
except ImportError:
    print("Not running in Google Colab.")
    print(f"Model files are saved in the current directory:")
    print(f"  - {model_filename}")
    print(f"  - {scaler_filename}")
    if le is not None:
        print(f"  - {le_filename}")

# ## 9. Inference Example (How to use the saved model)


# Load the saved model and make predictions
loaded_model = joblib.load(model_filename)
loaded_scaler = joblib.load(scaler_filename)

# Take a sample from test set for demonstration
sample = X_test.iloc[:3]
sample_scaled = loaded_scaler.transform(sample)

# Predict
predictions = loaded_model.predict(sample_scaled)
probabilities = loaded_model.predict_proba(sample_scaled)

print("Inference Results on Sample Data:")
print("=" * 50)
for i in range(len(sample)):
    pred_label = predictions[i]
    if le is not None:
        pred_label = le.inverse_transform([predictions[i]])[0]
    confidence = probabilities[i].max() * 100
    print(f"\nSample {i+1}:")
    print(f"  Prediction: {pred_label}")
    print(f"  Confidence: {confidence:.2f}%")
    print(f"  Probabilities: {dict(zip(loaded_model.classes_, probabilities[i].round(4)))}")

# ---
# 
# ## 📊 Summary
# 
# | Component | Details |
# |-----------|----------|
# | **Dataset** | ALS Voice Phonation Dataset |
# | **Task** | Binary Classification (ALS vs Healthy) |
# | **Model** | Logistic Regression |
# | **Preprocessing** | StandardScaler, LabelEncoder |
# | **Evaluation** | Accuracy, Precision, Recall, F1, ROC-AUC |
# | **Saved Files** | Model (.pkl), Scaler (.pkl), LabelEncoder (.pkl) |