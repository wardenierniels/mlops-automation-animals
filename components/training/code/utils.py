import os
import numpy as np
from PIL import Image
from glob import glob

def load_data(data_folder, classes=["pandas", "cats", "dogs"]):
    X = []
    y = []
    for idx, animal in enumerate(classes):
        folder_path = os.path.join(data_folder, animal)
        for img_path in glob(os.path.join(folder_path, "*.jpg")):
            img = Image.open(img_path).convert("RGB")
            img_array = np.array(img, dtype=np.float32) / 255.0
            X.append(img_array)
            label = np.zeros(len(classes), dtype=np.float32)
            label[idx] = 1.0
            y.append(label)
    return np.array(X), np.array(y)
