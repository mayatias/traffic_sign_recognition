import torch
from sklearn.metrics import accuracy_score

def evaluate_test(model, test_loader, criterion, device, model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
    test_loss = running_loss / len(test_loader)
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    test_acc = accuracy_score(all_labels.numpy(), all_preds.numpy())
    print("\ntest results")
    print(f"test loss: {test_loss:.4f}")
    print(f"test accuracy: {test_acc:.4f}")
    return test_loss, test_acc