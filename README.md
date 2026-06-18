# Plant Recognition and Disease Detection

Bu proje, bitki turu tanima ve bitki hastaligi tespiti yapmak icin gelistirilmis web tabanli bir uygulamadir. Yuklenen bitki gorselinden:

- bitki sinifini tahmin eder,
- bitki hastalik/zarar durumu tahmin eder,
- hastalik aciklamasi ve tedavi/mucadele oneri planini gosterir.

Uygulama `app.py` uzerinden Streamlit ile calisir ve `disease_info.json` ile `treatment_details.json` dosyalarini kullanarak sonuca dair bilgiler saglar.

## Kullanilan veri setleri

Bu proje, asagidaki Kaggle veri setlerinden yararlanir:

- https://www.kaggle.com/datasets/ai4a-lab/herb-plant-classification-dataset
- https://www.kaggle.com/datasets/jawadali1045/20k-multi-class-crop-disease-images

### Veri setlerinin rolu

- `herb-plant-classification-dataset`: bitki sinifi tanima modeli icin kullanildi.
- `20k-multi-class-crop-disease-images`: bitki hastalik/zarar siniflandirmasi icin kullanildi.

## Proje yapisi

- `app.py`: Streamlit tabanli web arayuzu.
- `predict.py`: tek resim tahmini yapmak icin CLI arac.
- `train.py`: bitki hastaligi modelini egitmek icin.
- `train_plant.py`: bitki tanima modelini egitmek icin.
- `prepare_dataset.py`: hastalik veri setini egitim/verifikasyon/test formatina hazirlar.
- `prepare_plant_dataset.py`: bitki veri setini hazirlar.
- `setup_dataset.ps1`: hastalik veri setini `data` klasorune kopyalamak icin script.
- `setup_plant_dataset.ps1`: bitki veri setini `data` klasorune kopyalamak icin script.
- `disease_info.json`: hastalik siniflari icin aciklamalar.
- `treatment_details.json`: hastaliklar icin tedavi/oneriler.
- `models/`: egitilmis model dosyalari ve sinif isimleri.
- `src/`: proje icin yardimci modul ve sinif bilgileri.
- `data/`: raw, processed ve test/train/validation veri klasorleri.

## Kurulum

1. Gereksinimleri yukleyin:

```bash
pip install -r requirements.txt
```

2. Kaggle veri setlerini indirin ve proje `data/` klasorune tasiyin.

3. Hastalik veri setini hazirlayin:

```bash
python prepare_dataset.py --zip data/archive.zip
```

4. Bitki tanima veri setini hazirlayin:

```bash
python prepare_plant_dataset.py --zip data/plant_archive.zip
```

Not: `setup_dataset.ps1` ve `setup_plant_dataset.ps1` scriptleri, veri seti arşivlerini dogru klasore kopyalamaya yardim eder.

## Model egitimi

### Hastalik modeli

GPU varsa:

```bash
python train.py --base efficientnetb0 --epochs 15 --fine-tune-epochs 8 --batch-size 32
```

CPU ya da daha hafif egitim icin:

```bash
python train.py --base mobilenetv2 --epochs 10 --fine-tune-epochs 4 --batch-size 16
```

Oluşan temel dosyalar:

```text
models/plant_disease_model.keras
models/best_model.keras
models/class_names.json
models/training_history.png
```

### Bitki tanima modeli

GPU ile:

```bash
python train_plant.py --base efficientnetb0 --epochs 14 --fine-tune-epochs 6 --batch-size 24
```

Daha hafif seçenek:

```bash
python train_plant.py --base mobilenetv2 --epochs 10 --fine-tune-epochs 4 --batch-size 16
```

Oluşan temel dosyalar:

```text
models/plant_recognition_model.keras
models/best_plant_model.keras
models/plant_class_names.json
models/plant_training_history.png
```

## Uygulamayi calistirma

```bash
streamlit run app.py
```

Tarayicida acilan sayfada bir bitki fotografi yukleyin. Uygulama size:

- tahmini bitki sinifini,
- hastalik/zararli sinifini,
- modelin guven skorunu,
- hastalik aciklamasini,
- tedavi ve mucadele oneri planini,
- onleme önerilerini.

## Tek resim tahmini

```bash
python predict.py path/to/image.jpg
```

## Onemli notlar

- Bu proje, profesyonel zirai teshis yerine on tarama amaclidir.
- Kimyasal veya biyolojik mucadelede yalnizca yerel uzman tavsiyeleri ve ruhsatli urunlerin kullanimi dikkate alinmalidir.
- Bitki tanima modeli ve hastalik modeli ayri calisir; birinin egitimi digerini dogrudan degistirmez.
- Veri setleri `Train/<sinif adi>/...` ve `Validation/<sinif adi>/...` yapisina gore islenir.

## Kaynaklar

- Kaggle: ai4a-lab/herb-plant-classification-dataset
- Kaggle: jawadali1045/20k-multi-class-crop-disease-images
