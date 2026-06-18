from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.disease_info import get_info, load_disease_info


def load_image(path: Path, image_size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((image_size, image_size))
    return np.expand_dims(np.asarray(image), axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one plant image.")
    parser.add_argument("image")
    parser.add_argument("--model", default="models/plant_disease_model.keras")
    parser.add_argument("--classes", default="models/class_names.json")
    parser.add_argument("--info", default="disease_info.json")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    class_names = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    disease_info = load_disease_info(args.info)
    probs = model.predict(load_image(Path(args.image), args.image_size), verbose=0)[0]
    idx = int(np.argmax(probs))
    label = class_names[idx]
    info = get_info(label, disease_info)

    print(json.dumps({
        "label": label,
        "confidence": float(probs[idx]),
        "info": info,
        "top_predictions": [
            {"label": class_names[i], "confidence": float(probs[i])}
            for i in np.argsort(probs)[-5:][::-1]
        ],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
