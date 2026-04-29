import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

def load_eurosat(data_root="./EuroSAT_RGB"):
    # 读取数据
    images, labels = [], []
    class_names = sorted(os.listdir(data_root))
    for label, name in enumerate(class_names):
        folder = os.path.join(data_root, name)
        for fname in os.listdir(folder):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                img = Image.open(os.path.join(folder, fname)).convert('RGB').resize((64, 64))
                img = np.array(img, dtype=np.float32) / 255.0
                images.append(img.flatten())
                labels.append(label)
    X = np.array(images)
    y = np.array(labels)

    # 划分训练集(60%)、验证集(20%)、测试集(20%)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

    return X_train, X_val, X_test, y_train, y_val, y_test, class_names