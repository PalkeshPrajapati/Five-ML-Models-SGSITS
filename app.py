"""
Flask ML Models GUI Application
Serves 5 trained ML models with a premium web interface.
"""
import os
import sys
import json
import re
import traceback
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# ── paths ──────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "Modles")          # …/MODELS
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024   # 100 MB
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR

# ── globals filled by lazy loaders ─────────────────────────────────────
audio_model = None
audio_config = None

video_model = None
video_feature_extractor = None

image_model = None
image_labels = None

text_model = None
text_tokenizer = None
text_label_encoder = None

numeric_model = None
numeric_scaler = None
numeric_feature_names = None

# ═══════════════════════════════════════════════════════════════════════
#  MODEL LOADERS (called once, on first request to that model)
# ═══════════════════════════════════════════════════════════════════════

def load_audio_model():
    global audio_model, audio_config
    if audio_model is not None:
        return
    import tensorflow as tf
    cfg_path   = os.path.join(MODELS_DIR, "AUDIO", "model_config.json")
    model_path = os.path.join(MODELS_DIR, "AUDIO", "gender_recognition_voice_model.h5")
    with open(cfg_path) as f:
        audio_config = json.load(f)
    audio_model = tf.keras.models.load_model(model_path, compile=False)
    print("[✓] Audio model loaded")


def load_video_model():
    global video_model, video_feature_extractor
    if video_model is not None:
        return
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    model_path = os.path.join(MODELS_DIR, "VIDEO", "violence_detection_model.h5")
    video_model = tf.keras.models.load_model(model_path, compile=False)
    video_feature_extractor = MobileNetV2(
        weights="imagenet", include_top=False,
        input_shape=(96, 96, 3), pooling="avg"
    )
    video_feature_extractor.trainable = False
    print("[✓] Video model loaded")


def load_image_model():
    global image_model, image_labels
    if image_model is not None:
        return
    import tensorflow as tf
    model_path = os.path.join(MODELS_DIR, "IMAGE", "face_emotion_model.h5")
    labels_path = os.path.join(MODELS_DIR, "IMAGE", "class_labels.json")
    image_model = tf.keras.models.load_model(model_path, compile=False)
    with open(labels_path) as f:
        image_labels = json.load(f)
    print("[✓] Image model loaded")


def load_text_model():
    global text_model, text_tokenizer, text_label_encoder
    if text_model is not None:
        return
    import torch, pickle
    from transformers import BertTokenizer, BertForSequenceClassification
    model_dir = os.path.join(MODELS_DIR, "TEXT")
    text_model = BertForSequenceClassification.from_pretrained(model_dir)
    text_tokenizer = BertTokenizer.from_pretrained(model_dir)
    with open(os.path.join(model_dir, "label_encoder.pkl"), "rb") as f:
        text_label_encoder = pickle.load(f)
    text_model.eval()
    print("[✓] Text model loaded")


def load_numeric_model():
    global numeric_model, numeric_scaler, numeric_feature_names
    if numeric_model is not None:
        return
    import joblib
    num_dir = os.path.join(MODELS_DIR, "NUMERIC")
    numeric_model  = joblib.load(os.path.join(num_dir, "als_logistic_regression_model.pkl"))
    numeric_scaler = joblib.load(os.path.join(num_dir, "als_scaler.pkl"))
    # Derive feature names from scaler
    numeric_feature_names = list(numeric_scaler.feature_names_in_) if hasattr(numeric_scaler, "feature_names_in_") else None
    print("[✓] Numeric model loaded")


# ═══════════════════════════════════════════════════════════════════════
#  INFERENCE HELPERS
# ═══════════════════════════════════════════════════════════════════════

def predict_audio(file_path):
    """Gender prediction from .wav file."""
    load_audio_model()
    import librosa
    cfg = audio_config
    sr       = cfg["sample_rate"]
    duration = cfg["duration"]
    n_mels   = cfg["n_mels"]
    hop      = cfg["hop_length"]
    n_fft    = cfg["n_fft"]
    max_len  = cfg["max_len"]
    t_mean   = cfg["train_mean"]
    t_std    = cfg["train_std"]

    y, _ = librosa.load(file_path, sr=sr, duration=duration)
    target_len = sr * duration
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                         hop_length=hop, n_fft=n_fft)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    if mel_db.shape[1] < max_len:
        mel_db = np.pad(mel_db, ((0, 0), (0, max_len - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :max_len]

    mel_db = (mel_db - t_mean) / (t_std + 1e-8)
    inp = mel_db[np.newaxis, ..., np.newaxis]
    prob = float(audio_model.predict(inp, verbose=0)[0][0])
    label = "Male" if prob > 0.5 else "Female"
    confidence = prob if prob > 0.5 else 1 - prob
    return {
        "prediction": label,
        "confidence": round(confidence * 100, 2),
        "probabilities": {"Male": round(prob * 100, 2),
                          "Female": round((1 - prob) * 100, 2)}
    }


def predict_video(file_path):
    """Violence detection from video file."""
    load_video_model()
    import cv2
    IMG_H, IMG_W, MAX_FRAMES = 96, 96, 10
    cap = cv2.VideoCapture(file_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return {"error": "Could not read video"}

    indices = np.linspace(0, total - 1, MAX_FRAMES, dtype=int) if total >= MAX_FRAMES else list(range(total))
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (IMG_W, IMG_H)).astype(np.float32) / 255.0
            frames.append(frame)
    cap.release()
    if not frames:
        return {"error": "No frames extracted"}
    while len(frames) < MAX_FRAMES:
        frames.append(frames[-1])
    frames = np.array(frames[:MAX_FRAMES], dtype=np.float32)

    features = video_feature_extractor.predict(frames, verbose=0, batch_size=MAX_FRAMES)
    features = np.expand_dims(features, axis=0)
    proba = video_model.predict(features, verbose=0)[0]
    classes = ["NonViolence", "Violence"]
    pred = int(np.argmax(proba))
    return {
        "prediction": classes[pred],
        "confidence": round(float(proba[pred]) * 100, 2),
        "probabilities": {c: round(float(proba[i]) * 100, 2) for i, c in enumerate(classes)}
    }


def predict_image(file_path):
    """Face emotion classification from image file."""
    load_image_model()
    from tensorflow.keras.preprocessing import image as keras_image
    img = keras_image.load_img(file_path, target_size=(48, 48), color_mode="grayscale")
    arr = keras_image.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = image_model.predict(arr, verbose=0)[0]
    result_probs = {}
    for idx_str, label in image_labels.items():
        result_probs[label] = round(float(preds[int(idx_str)]) * 100, 2)
    pred_idx = int(np.argmax(preds))
    return {
        "prediction": image_labels[str(pred_idx)],
        "confidence": round(float(preds[pred_idx]) * 100, 2),
        "probabilities": result_probs
    }


def predict_text(poem_text):
    """Poem genre classification from text."""
    load_text_model()
    import torch
    cleaned = re.sub(r"http\S+|www\S+", "", str(poem_text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    enc = text_tokenizer(
        cleaned, add_special_tokens=True, max_length=256,
        padding="max_length", truncation=True,
        return_attention_mask=True, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = text_model(input_ids=enc["input_ids"],
                             attention_mask=enc["attention_mask"])
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_genre = text_label_encoder.inverse_transform([pred_idx])[0]
    all_scores = {}
    for i in range(len(probs)):
        genre = text_label_encoder.inverse_transform([i])[0]
        all_scores[genre] = round(float(probs[i]) * 100, 2)
    all_scores = dict(sorted(all_scores.items(), key=lambda x: x[1], reverse=True))
    return {
        "prediction": pred_genre,
        "confidence": round(float(probs[pred_idx]) * 100, 2),
        "probabilities": all_scores
    }


def predict_numeric(feature_values):
    """ALS diagnosis from numeric features."""
    load_numeric_model()
    import pandas as pd
    if numeric_feature_names:
        df = pd.DataFrame([feature_values], columns=numeric_feature_names)
    else:
        df = pd.DataFrame([feature_values])
    scaled = numeric_scaler.transform(df)
    pred = int(numeric_model.predict(scaled)[0])
    proba = numeric_model.predict_proba(scaled)[0]
    classes = {0: "Healthy (No ALS)", 1: "ALS Positive"}
    return {
        "prediction": classes.get(pred, str(pred)),
        "confidence": round(float(proba[pred]) * 100, 2),
        "probabilities": {classes.get(i, str(i)): round(float(proba[i]) * 100, 2)
                          for i in range(len(proba))}
    }


# ═══════════════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/audio", methods=["GET", "POST"])
def audio():
    result = None
    error = None
    if request.method == "POST":
        try:
            f = request.files.get("audio_file")
            if not f or f.filename == "":
                error = "Please upload a .wav audio file."
            else:
                fname = secure_filename(f.filename)
                path = os.path.join(UPLOAD_DIR, fname)
                f.save(path)
                result = predict_audio(path)
        except Exception as e:
            error = str(e)
            traceback.print_exc()
    return render_template("audio.html", result=result, error=error)


@app.route("/video", methods=["GET", "POST"])
def video():
    result = None
    error = None
    if request.method == "POST":
        try:
            f = request.files.get("video_file")
            if not f or f.filename == "":
                error = "Please upload a video file (.mp4, .avi, etc.)."
            else:
                fname = secure_filename(f.filename)
                path = os.path.join(UPLOAD_DIR, fname)
                f.save(path)
                result = predict_video(path)
                if "error" in result:
                    error = result["error"]
                    result = None
        except Exception as e:
            error = str(e)
            traceback.print_exc()
    return render_template("video.html", result=result, error=error)


@app.route("/image", methods=["GET", "POST"])
def image():
    result = None
    error = None
    if request.method == "POST":
        try:
            f = request.files.get("image_file")
            if not f or f.filename == "":
                error = "Please upload an image file (.jpg, .png, etc.)."
            else:
                fname = secure_filename(f.filename)
                path = os.path.join(UPLOAD_DIR, fname)
                f.save(path)
                result = predict_image(path)
        except Exception as e:
            error = str(e)
            traceback.print_exc()
    return render_template("image.html", result=result, error=error)


@app.route("/text", methods=["GET", "POST"])
def text():
    result = None
    error = None
    poem_input = ""
    if request.method == "POST":
        try:
            poem_input = request.form.get("poem_text", "").strip()
            if not poem_input:
                error = "Please enter some poem text."
            else:
                result = predict_text(poem_input)
        except Exception as e:
            error = str(e)
            traceback.print_exc()
    return render_template("text.html", result=result, error=error, poem_input=poem_input)


@app.route("/numeric", methods=["GET", "POST"])
def numeric():
    result = None
    error = None
    feature_names = None
    # Pre-load feature names for the form
    try:
        load_numeric_model()
        feature_names = numeric_feature_names
    except:
        pass

    if request.method == "POST":
        try:
            # Check for CSV upload first
            csv_file = request.files.get("csv_file")
            if csv_file and csv_file.filename:
                import pandas as pd
                fname = secure_filename(csv_file.filename)
                path = os.path.join(UPLOAD_DIR, fname)
                csv_file.save(path)
                df = pd.read_csv(path)
                # Use the first row
                if feature_names:
                    # Try to align columns
                    available = [c for c in feature_names if c in df.columns]
                    if len(available) >= len(feature_names) * 0.5:
                        row = df[feature_names].iloc[0].tolist()
                    else:
                        row = df.iloc[0].tolist()
                else:
                    row = df.iloc[0].tolist()
                result = predict_numeric(row)
            else:
                # Manual form input
                if feature_names:
                    vals = []
                    for fn in feature_names:
                        v = request.form.get(fn, "0")
                        vals.append(float(v) if v else 0.0)
                    result = predict_numeric(vals)
                else:
                    error = "Could not load model feature names."
        except Exception as e:
            error = str(e)
            traceback.print_exc()
    return render_template("numeric.html", result=result, error=error,
                           feature_names=feature_names)


# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  🚀 ML Models Flask App")
    print("  Open http://127.0.0.1:5000 in your browser")
    print("=" * 60)
    app.run(debug=True, host="127.0.0.1", port=5000)
