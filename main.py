import torch
from evaluate_test import evaluate_test
from pipeline_setup import make_data_loaders, make_training_parts, print_model_parameter_count
from training import train_model

lr = 1e-4
epochs = 20
batch_size = 16
root_dir = "GTSRB_dataset"
test_ratio = 0.2
seed = 42
img_size = 64
model_path = "best_model.pth"

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print_model_parameter_count(device, img_size)
    train_loader, val_loader, test_loader = make_data_loaders(root_dir=root_dir, batch_size=batch_size,
                                                              img_size=img_size, test_ratio=test_ratio, seed=seed)
    model, optimizer, criterion = make_training_parts(device, lr)
    train_model(model=model, train_loader=train_loader, val_loader=val_loader,
                optimizer=optimizer, criterion=criterion, device=device, epochs=epochs)
    evaluate_test(model=model, test_loader=test_loader, criterion=criterion,
                  device=device, model_path=model_path)

if __name__ == "__main__":
    main()