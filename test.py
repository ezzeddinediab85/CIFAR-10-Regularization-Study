
import os
import numpy as np
import pandas as pd

DATASET_PATH = r"C:\Users\ezzed\OneDrive\Desktop\Datasets\cifar_10"

X_train = np.load(os.path.join(DATASET_PATH, "train.npy"))
X_test = np.load(os.path.join(DATASET_PATH, "test.npy"))
y_train = pd.read_csv(os.path.join(DATASET_PATH, "trainLabels.csv"))

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(X_train.dtype)
print(X_test.dtype)
print(y_train.head())
