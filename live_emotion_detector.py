from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms


# =========================
# config
# =========================
MODEL_PATH = "emotion_model_best.pth"
CAMERA_INDEX = 0
FACE_SCALE_FACTOR = 1.2
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (60, 60)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# model (must match training)
# =========================
class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EmotionCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32, dropout=0.10),   # 64 -> 32
            ConvBlock(32, 64, dropout=0.12),  # 32 -> 16
            ConvBlock(64, 128, dropout=0.15), # 16 -> 8
            ConvBlock(128, 256, dropout=0.18) # 8 -> 4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


# =========================
# utils
# =========================
def load_checkpoint(model_path: str):
    checkpoint = torch.load(model_path, map_location=DEVICE)
    class_names = checkpoint["class_names"]
    image_size = checkpoint["image_size"]

    model = EmotionCNN(num_classes=len(class_names), dropout=0.35).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, class_names, image_size


def build_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def preprocess_face(face_bgr: np.ndarray, transform) -> torch.Tensor:
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    pil_image = Image.fromarray(gray)
    tensor = transform(pil_image).unsqueeze(0)
    return tensor.to(DEVICE)


def predict_emotion(
    model: nn.Module,
    face_bgr: np.ndarray,
    transform,
    class_names: list[str]
):
    input_tensor = preprocess_face(face_bgr, transform)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    emotion = class_names[pred_idx.item()]
    confidence = conf.item()

    return emotion, confidence


def create_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise RuntimeError("could not load haar cascade face detector")

    return detector


def draw_label(frame, x, y, text):
    cv2.putText(
        frame,
        text,
        (x, max(y - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )


def crop_with_margin(frame: np.ndarray, x: int, y: int, w: int, h: int, margin: float = 0.15):
    height, width = frame.shape[:2]

    mx = int(w * margin)
    my = int(h * margin)

    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(width, x + w + mx)
    y2 = min(height, y + h + my)

    return frame[y1:y2, x1:x2]


# =========================
# main
# =========================
def main():
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            f"model file not found: {Path(MODEL_PATH).resolve()}\n"
            f"put emotion_model_best.pth near this script"
        )

    model, class_names, image_size = load_checkpoint(MODEL_PATH)
    transform = build_transform(image_size)
    detector = create_face_detector()

    print(f"device: {DEVICE}")
    print(f"classes: {class_names}")
    print(f"image_size: {image_size}")
    print("press 'q' to quit")

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("could not open webcam")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("failed to read frame")
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = detector.detectMultiScale(
            gray_frame,
            scaleFactor=FACE_SCALE_FACTOR,
            minNeighbors=FACE_MIN_NEIGHBORS,
            minSize=FACE_MIN_SIZE
        )

        for (x, y, w, h) in faces:
            face_crop = crop_with_margin(frame, x, y, w, h, margin=0.12)

            if face_crop.size == 0:
                continue

            emotion, confidence = predict_emotion(
                model=model,
                face_bgr=face_crop,
                transform=transform,
                class_names=class_names
            )

            label = f"{emotion} ({confidence:.2f})"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            draw_label(frame, x, y, label)

        cv2.imshow("live emotion detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()