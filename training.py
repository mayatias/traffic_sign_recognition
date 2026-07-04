from train import train_epoch
from evaluation import evaluate
import torch
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

def plot_loss(train_losses, val_losses, save_path="loss_curve.png"):
    epochs = range(1, len(train_losses) + 1)
    plt.figure()
    plt.plot(epochs, train_losses, label="train loss")
    plt.plot(epochs, val_losses, label="val loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("loss curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def train_model(model, train_loader, val_loader, optimizer, criterion, device, epochs):
    writer = SummaryWriter(log_dir="runs/experiment_1")
    best_acc = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("accuracy/train", train_acc, epoch)
        writer.add_scalar("accuracy/val", val_acc, epoch)
        print(f"\nepoch {epoch+1}/{epochs}")
        print(f"train loss: {train_loss:.4f} | accuracy: {train_acc:.4f}")
        print(f"val loss:   {val_loss:.4f} | accuracy: {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
    writer.close()
    return train_losses, val_losses

def final_train(model, loader, optimizer, criterion, device, epochs):
    writer = SummaryWriter(log_dir="runs/final_model")
    train_losses = []
    for epoch in range(epochs):
        model.train()
        running_loss = 0
        correct = 0
        total = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        avg_loss = running_loss / len(loader)
        acc = correct / total
        train_losses.append(avg_loss)
        writer.add_scalar("loss/train", avg_loss, epoch)
        writer.add_scalar("accuracy/train", acc, epoch)
        print(f"[final] epoch {epoch+1}/{epochs} | loss: {avg_loss:.4f} | accuracy: {acc:.4f}")
    torch.save(model.state_dict(), "final_model.pth")
    writer.close()
    return model, train_losses