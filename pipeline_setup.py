from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from CNN import CNN
from preprocessing import GTSRBDataset, get_transforms, load_data, split_data

def resolve_image_paths(df, root_dir):
    df = df.copy()
    root_path = Path(root_dir)
    df["Path"] = df["Path"].apply(lambda path: str(root_path / path))
    return df

def make_loader(df, transform, batch_size, augmentation=False, img_size=64, shuffle=False):
    dataset = GTSRBDataset(image_paths=df["Path"].values, labels=df["ClassId"].values,
                           transform=transform, augmentation=augmentation, img_size=img_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def make_data_loaders(root_dir, batch_size, img_size, test_ratio, seed):
    train_df = resolve_image_paths(load_data(root_dir=root_dir), root_dir)
    train_df, val_df = split_data(train_df, test_size=test_ratio, seed=seed)
    train_tf, val_tf = get_transforms(img_size=img_size)
    test_df = pd.read_csv(Path(root_dir) / "Test.csv")
    test_df = resolve_image_paths(test_df, root_dir)
    train_loader = make_loader(train_df, train_tf, batch_size, True, img_size, True)
    val_loader = make_loader(val_df, val_tf, batch_size, False, img_size, False)
    test_loader = make_loader(test_df, val_tf, batch_size, False, img_size, False)
    return train_loader, val_loader, test_loader

def make_training_parts(device, lr):
    model = CNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    return model, optimizer, criterion

def print_model_parameter_count(device, img_size):
    model = CNN().to(device)
    with torch.no_grad():
        model(torch.zeros(1, 3, img_size, img_size, device=device))
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model parameters: total={total_params:,} | trainable={trainable_params:,}")