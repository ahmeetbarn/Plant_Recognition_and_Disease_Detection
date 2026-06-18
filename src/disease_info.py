from __future__ import annotations

import json
from pathlib import Path


def load_disease_info(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def get_info(label: str, info: dict) -> dict:
    return info.get(label) or {
        "crop": "Bilinmiyor",
        "status": "Hasta olabilir",
        "disease": label,
        "summary": "Bu sınıf için özel açıklama bulunamadı. Görsel tahmini dikkatle yorumlayın.",
        "actions": [
            "Bitkiyi yakından kontrol edin ve hastalıklı yaprakları uzaklaştırın.",
            "Sulama, havalandırma ve tarla hijyenini iyileştirin.",
            "Yerel ziraat mühendisine veya il/ilçe tarım birimine danışın."
        ],
        "prevention": [
            "Temiz fide/tohum kullanın.",
            "Dayanıklı çeşit ve münavebe uygulayın.",
            "Aynı hastalık belirtilerini birkaç gün takip edin."
        ],
        "note": "Kimyasal mücadelede yalnızca bölgenizde ruhsatlı ürünleri etikete uygun kullanın."
    }
