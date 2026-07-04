import torch
from sklearn.metrics import accuracy_score
from tqdm.auto import tqdm

def evaluate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(val_loader, desc="eval batches", leave=False)):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(labels.cpu())
            print(f"eval batch {batch_idx + 1}/{len(val_loader)} completed")
    val_loss = running_loss / len(val_loader)
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    accuracy = accuracy_score(all_targets.numpy(), all_preds.numpy())
    return val_loss, accuracy