import os
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

RAW_PATH = 'dataset'
STEM_PATH = 'dataset_stemmed'

os.makedirs(STEM_PATH, exist_ok=True)

factory = StemmerFactory()
stemmer = factory.create_stemmer()

files = [f for f in os.listdir(RAW_PATH) if f.endswith('.txt')]
total = len(files)

for i, file in enumerate(files, start=1):
    print(f"[{i}/{total}] Processing {file}...")

    with open(os.path.join(RAW_PATH, file), 'r', encoding='utf-8') as f:
        text = f.read().lower()

    text = stemmer.stem(text)

    with open(os.path.join(STEM_PATH, file), 'w', encoding='utf-8') as f:
        f.write(text)

print("✅ Preprocessing selesai!")
