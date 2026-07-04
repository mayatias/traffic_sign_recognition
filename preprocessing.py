import cv2
import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image

def load_data(root_dir):
    train_df = pd.read_csv(os.path.join(root_dir, "Train.csv"))
    return train_df

def split_data(df, test_size=0.2, seed=42):
    train_df, val_df = train_test_split(df, test_size=test_size, stratify=df["ClassId"], random_state=seed)
    return train_df, val_df

def get_transforms(img_size=64):
    train_transform = transforms.Compose([transforms.Resize((img_size, img_size)),
                                          transforms.RandomApply([transforms.ColorJitter(brightness=0.3, contrast=0.3)], p=0.5),
                                          transforms.RandomRotation(10), transforms.ToTensor(),
                                          transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)])
    val_transform = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(),
                                        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)])
    return train_transform, val_transform

def compute_class_weights(train_df):
    labels = train_df["ClassId"].values
    weights = compute_class_weight(class_weight="balanced", classes=np.unique(labels), y=labels)
    return torch.tensor(weights, dtype=torch.float)

def augment_brightness(img):
    night = cv2.convertScaleAbs(img, alpha=0.5, beta=-40)
    dark = cv2.convertScaleAbs(img, alpha=0.8, beta=-20)
    bright = cv2.convertScaleAbs(img, alpha=1.2, beta=20)
    very_bright = cv2.convertScaleAbs(img, alpha=1.5, beta=40)
    return [night, dark, bright, very_bright]

def augment_blur(img):
    return [cv2.GaussianBlur(img, (3, 3), 0)]

def augment_rotation(img):
    h, w = img.shape[:2]
    angles = [-10, -5, 5, 10]
    results = []
    for angle in angles:
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
        results.append(cv2.warpAffine(img, M, (w, h)))
    return results

def preprocess(img, img_size=64):
    return cv2.resize(img, (img_size, img_size))

class GTSRBDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None, augmentation=False, img_size=64):
        self.transform = transform
        self.augmentation = augmentation
        self.samples = []
        self.prepare_dataset(image_paths, labels, img_size)
    def prepare_dataset(self, image_paths, labels, img_size):
        for img_path, label in zip(image_paths, labels):
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = preprocess(img, img_size)
            self.samples.append((img, label)) # original
            if not self.augmentation:
                continue
            for aug_img in augment_brightness(img): # brightness
                self.samples.append((aug_img, label))
            for aug_img in augment_blur(img): # blur
                self.samples.append((aug_img, label))
            for aug_img in augment_rotation(img): # rotation
                self.samples.append((aug_img, label))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        img, label = self.samples[idx]
        img = img.astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        return img, label
