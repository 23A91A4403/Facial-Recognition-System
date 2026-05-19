# data_loader.py
import os
import cv2
import pandas as pd
from torch.utils.data import Dataset, DataLoader

class FairFaceDataset(Dataset):
    def __init__(self, metadata_path, root_dir, transform=None):
        self.metadata = pd.read_csv(metadata_path)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.metadata.iloc[idx, 0])
        image = cv2.imread(img_name)
        if self.transform:
            image = self.transform(image)
        return image, self.metadata.iloc[idx, 1:]
