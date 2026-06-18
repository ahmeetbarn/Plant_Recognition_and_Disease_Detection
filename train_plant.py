from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf


AUTOTUNE = tf.data.AUTOTUNE


def make_datasets(data_dir: Path, image_size: int, batch_size: int):
    train_dir = data_dir / "train"
    validation_dir = data_dir / "validation"
    if not train_dir.exists():
        raise FileNotFoundError(f"Missing train directory: {train_dir}")
    if not validation_dir.exists():
        raise FileNotFoundError(f"Missing validation directory: {validation_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    class_names = train_ds.class_names
    validation_ds = tf.keras.utils.image_dataset_from_directory(
        validation_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_ds.prefetch(AUTOTUNE), validation_ds.prefetch(AUTOTUNE), class_names


def build_model(num_classes: int, image_size: int, base_name: str):
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.10)(x)
    x = tf.keras.layers.RandomZoom(0.14)(x)
    x = tf.keras.layers.RandomContrast(0.16)(x)

    if base_name == "mobilenetv2":
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
        base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(image_size, image_size, 3))
    else:
        preprocess = tf.keras.applications.efficientnet.preprocess_input
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(image_size, image_size, 3))

    base.trainable = False
    x = preprocess(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def plot_history(history, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history.get("accuracy", []), label="train")
    plt.plot(history.history.get("val_accuracy", []), label="validation")
    plt.title("Plant accuracy")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history.get("loss", []), label="train")
    plt.plot(history.history.get("val_loss", []), label="validation")
    plt.title("Plant loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train plant recognition classifier.")
    parser.add_argument("--data-dir", default="data/plant_processed")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--fine-tune-epochs", type=int, default=6)
    parser.add_argument("--base", choices=["efficientnetb0", "mobilenetv2"], default="efficientnetb0")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    train_ds, validation_ds, class_names = make_datasets(Path(args.data_dir), args.image_size, args.batch_size)
    model, base = build_model(len(class_names), args.image_size, args.base)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(model_dir / "best_plant_model.keras", monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(train_ds, validation_data=validation_ds, epochs=args.epochs, callbacks=callbacks)

    if args.fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers[:-25]:
            layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
        fine_history = model.fit(train_ds, validation_data=validation_ds, epochs=args.fine_tune_epochs, callbacks=callbacks)
        for key, values in fine_history.history.items():
            history.history.setdefault(key, []).extend(values)

    model.save(model_dir / "plant_recognition_model.keras")
    (model_dir / "plant_class_names.json").write_text(json.dumps(class_names, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_history(history, model_dir / "plant_training_history.png")
    print(f"Saved plant model to {model_dir / 'plant_recognition_model.keras'}")


if __name__ == "__main__":
    main()
