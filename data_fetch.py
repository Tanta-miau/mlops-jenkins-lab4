import kagglehub
import pandas as pd
import os

data_dir = "data"
os.makedirs(data_dir, exist_ok=True)

# Скачиваем датасет
path = kagglehub.dataset_download("crawlfeeds/zara-us-fashion-products-dataset")
print(f"Dataset downloaded to: {path}")

# Ищем JSON-файл (основной файл датасета)
for file in os.listdir(path):
    if file.endswith('.json'):
        src = os.path.join(path, file)
        dst = os.path.join(data_dir, 'zara_products.csv')
        # Читаем JSON (pandas умеет читать JSON-массивы)
        df = pd.read_json(src)
        df.to_csv(dst, index=False)
        print(f"Data saved to {dst}")
        print(f"Shape: {df.shape}")
        break
