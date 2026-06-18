from __future__ import annotations

import re


ALIASES = {
    "becterial blight in rice": "Bacterial Blight in Rice",
    "bacterial blight in rice": "Bacterial Blight in Rice",
    "bacterial_blight in cotton": "Bacterial Blight in Cotton",
    "bacterial blight in cotton": "Bacterial Blight in Cotton",
    "wheat brown leaf rust": "Wheat Brown leaf Rust",
    "wheat___yellow_rust": "Wheat Yellow Rust",
    "common_rust": "Common Rust",
    "gray_leaf_spot": "Gray Leaf Spot",
    "thirps on  cotton": "Thrips on Cotton",
    "thirps on cotton": "Thrips on Cotton",
}


def normalize_label(label: str) -> str:
    key = re.sub(r"\s+", " ", label.replace("_", " ")).strip().lower()
    if key in ALIASES:
        return ALIASES[key]
    cleaned = re.sub(r"\s+", " ", label.replace("_", " ")).strip()
    return cleaned[:1].upper() + cleaned[1:]


def is_healthy_label(label: str) -> bool:
    return "healthy" in normalize_label(label).lower()
