import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import FashionMNIST
import torch.nn.functional as F
from itertools import product
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================
# DEVICE
# ==============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ==============================================================
# HYPERPARAMETERS
# ==============================================================
param_grid = {
    "lr": [ 5e-4],
    "num_conv_layers": [2],
    "num_filters": [ 32],
    "batch_size": [32, ],
}
epochs = 40

# ==============================================================
# DATA LOADING
# ==============================================================
def load_and_prepare_data(debug=False):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.286,), (0.353,))
    ])
    train_dataset = FashionMNIST(root="data", train=True, transform=transform, download=True)
    test_dataset = FashionMNIST(root="data", train=False, transform=transform, download=True)

    val_size = int(0.1 * len(train_dataset)) 
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

    if debug:
        train_dataset = torch.utils.data.Subset(train_dataset, range(512))
        val_dataset = torch.utils.data.Subset(val_dataset, range(128))
        test_dataset = torch.utils.data.Subset(test_dataset, range(128))

    return train_dataset, val_dataset, test_dataset

# ==============================================================
# MODEL
# ==============================================================
class FlexibleCNN(nn.Module):
    def __init__(self, num_conv_layers=2, num_filters=16, num_classes=10, dropout=0.5):
        super().__init__()

        layers = []
        in_channels = 1
        out_channels = num_filters

        for i in range(num_conv_layers):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2, 2))
            in_channels = out_channels
            out_channels *= 2

        self.conv_layers = nn.Sequential(*layers)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)
            dummy_out = self.conv_layers(dummy)
            flat_dim = dummy_out.view(1, -1).size(1)

        self.classifier = nn.Sequential(
            nn.Linear(flat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.conv_layers(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# ==============================================================
# TRAINING & EVALUATION
# ==============================================================
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        _, predicted = outputs.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
    return running_loss / total, correct / total

@torch.no_grad()
def evaluate_model(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        outputs = model(x)
        loss = criterion(outputs, y)
        running_loss += loss.item() * x.size(0)
        _, predicted = outputs.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
    return running_loss / total, correct / total


def plot_training_curves(train_losses, val_losses, val_accuracies, save_path=None, title_suffix=""):
    assert len(train_losses) == len(val_losses) == len(val_accuracies), "Listes de longueurs différentes"
    epochs = list(range(1, len(train_losses) + 1))

    # convertit en % si pas déjà le cas
    val_acc_plot = [a*100 if a <= 1.0 else a for a in val_accuracies]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # --- Courbes de loss
    axes[0].plot(epochs, train_losses, marker='o', linestyle='-', label='Train Loss')
    axes[0].plot(epochs, val_losses,   marker='s', linestyle='-', label='Val Loss')
    axes[0].set_title(f"Courbes de Loss{title_suffix}")
    axes[0].set_xlabel("Époques")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # --- Courbe d'accuracy 
    axes[1].plot(epochs, val_acc_plot, marker='^', linestyle='-', label='Val Accuracy')
    axes[1].set_title(f"Courbe d'Accuracy (Validation){title_suffix}")
    axes[1].set_xlabel("Époques")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

# ==============================================================
# MAIN EXPERIMENT LOOP
# ==============================================================
def run_experiments():
    train_dataset, val_dataset, test_dataset = load_and_prepare_data(debug=False)
    results_summary = []
    best_val_acc = 0.0
    best_params = None

    for lr, num_conv_layers, num_filters, batch_size in product(
        param_grid["lr"], param_grid["num_conv_layers"], param_grid["num_filters"], param_grid["batch_size"]
    ):
        print(f"\nTraining CNN with lr={lr}, conv_layers={num_conv_layers}, filters={num_filters}, batch_size={batch_size}")
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        model = FlexibleCNN(num_conv_layers=num_conv_layers, num_filters=num_filters).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

        best_val = 0.0
        best_epoch = 0
        train_losses, val_losses, val_accs = [], [], []

        for epoch in range(epochs):
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_acc = evaluate_model(model, val_loader, criterion)
            scheduler.step(val_acc)

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_accs.append(val_acc) 

            if val_acc > best_val:
                best_val = val_acc
                best_epoch = epoch + 1
                torch.save(model.state_dict(), "best_tmp.pt")

            print(f"Epoch [{epoch+1}/{epochs}]  Train acc: {train_acc:.4f}  Val acc: {val_acc:.4f}")

        results_summary.append({
            "lr": lr,
            "conv_layers": num_conv_layers,
            "filters": num_filters,
            "batch": batch_size,
            "best_val_acc": round(best_val, 4),
            "best_epoch": best_epoch
        })

        if best_val > best_val_acc:
            best_val_acc = best_val
            best_params = {
                "lr": lr,
                "num_conv_layers": num_conv_layers,
                "num_filters": num_filters,
                "batch_size": batch_size
            }
            torch.save(model.state_dict(), "best_cnn_overall.pt")

    print("\nBest hyperparameters:", best_params)
    print(f"Validation accuracy: {best_val_acc:.4f}")

    best_model = FlexibleCNN(
        num_conv_layers=best_params["num_conv_layers"],
        num_filters=best_params["num_filters"]
    ).to(device)
    best_model.load_state_dict(torch.load("best_cnn_overall.pt"))

    test_loader = DataLoader(test_dataset, batch_size=best_params["batch_size"], shuffle=False)
    criterion = nn.CrossEntropyLoss()
    _, test_acc = evaluate_model(best_model, test_loader, criterion)
    print(f"Test accuracy with best model: {test_acc:.4f}")

    plot_training_curves(train_losses, val_losses, val_accs,
                     save_path="cnn_accuracy_losses.png",
                     title_suffix=" (meilleure config)")

    # ==============================================================
    # RÉCAPITULATIF FINAL
    # ==============================================================
    sorted_results = sorted(results_summary, key=lambda x: x["best_val_acc"], reverse=True)
    print("\n=== RÉCAPITULATIF COMPLET DES MEILLEURES VALIDATIONS ===")
    for res in sorted_results:
        print(f"lr={res['lr']:<7} | conv={res['conv_layers']} | filtres={res['filters']:<2} | "
              f"batch={res['batch']:<3} | val_acc={res['best_val_acc']:.4f} | epoch={res['best_epoch']}")

    # Sauvegarde CSV
    df = pd.DataFrame(sorted_results)
    df.to_csv("cnn_results_summary.csv", index=False)
    print("\nRésumé complet enregistré dans 'cnn_results_summary.csv'")

# ==============================================================
# MAIN
# ==============================================================
if __name__ == "__main__":
    run_experiments()
