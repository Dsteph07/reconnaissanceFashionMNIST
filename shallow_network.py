import torch 
from torch import nn 
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import FashionMNIST
import numpy as np
from itertools import product

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

# =============================================================================
# CONFIGURATION
# =============================================================================

param_grid = {
    "lr": [0.1, 0.001, 0.00005], 
    "hidden_size": [64, 128], 
    "batch_size": [32, 64]
}

epochs = 20  # nb d epochs alors ca peut paraitre un peu grand mais veux réeellement voir au fil du temps 


# =============================================================================
# CHARGEMENT ET PRÉPARATION DES DONNÉES
# =============================================================================

def load_and_prepare_data(debug=False):
    """
    Charge et prépare les données pour nous donner les set de train/validation/test
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.286,), (0.353,)),
        transforms.Lambda(lambda x: x.view(-1)) 
    ])
    
    train_dataset = FashionMNIST(root='data', train=True, transform=transform, download=True)
    test_dataset = FashionMNIST(root='data', train=False, transform=transform, download=True)
    
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
    if debug: 
        print(f"Données préparées:")
        print(f"- Train: {len(train_dataset)} images")
        print(f"- Validation: {len(val_dataset)} images") 
        print(f"- Test: {len(test_dataset)} images")
    
    return train_dataset, val_dataset, test_dataset

# =============================================================================
# ARCHITECTURE DU RÉSEAU
# =============================================================================

class ShallowMLP(nn.Module):
    """
    MLP à une couche cachée avec sortie linéaire comme demandé dans la partie 2 
    Architecture: Input -> Hidden (ReLU) -> Output (Linear)
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ShallowMLP, self).__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.output = nn.Linear(hidden_size, output_size)
        
        self._initialize_weights() # initialisation des poids => important pour la reproductibilité

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x):
        x = self.hidden(x)
        x = self.relu(x) # a revoir relu 
        x = self.output(x)
        return x

# =============================================================================
# FONCTIONS D'ENTRAÎNEMENT ET D'ÉVALUATION
# =============================================================================

def train_epoch(model, dataloader, loss_fn, optimizer):
    """Entraîne le modèle pour une epoch complète"""
    model.train()
    total_loss = 0
    
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        # Forward pass
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)

def evaluate_model(model, dataloader, loss_fn):
    """Évalue le modèle sur un dataset de validation/test"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            loss = loss_fn(outputs, y)
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
    
    accuracy = correct / total
    avg_loss = total_loss / len(dataloader)
    return accuracy, avg_loss

# =============================================================================
# RECHERCHE SYSTÉMATIQUE DES HYPERPARAMÈTRES
# =============================================================================

def hyperparameter_search():
    """
    Méthodologie de recherche des hyperparamètres avec validation croisée
    """
    print("=" * 60)
    print("DÉBUT DE LA RECHERCHE D'HYPERPARAMÈTRES")
    print("=" * 60)
    
    # step 1 : chargement des données
    train_dataset, val_dataset, test_dataset = load_and_prepare_data()
    
    input_size = 28 * 28  # entrée 
    output_size = 10      # sortie
    
    best_accuracy = 0
    best_params = {}
    best_model = None
    all_results = []
    
    # step 2 : on genere toutes les combinaisons possibles 
    param_combinations = list(product(
        param_grid["lr"], 
        param_grid["hidden_size"], 
        param_grid["batch_size"]
    ))
    print(f"Nombre de combinaisons à tester: {len(param_combinations)}")
    
    # step 3 : boucle principale de test
    for i, (lr, hidden_size, batch_size) in enumerate(param_combinations): # pour chaque combinaisons possibles 
        print(f"\n--- Combinaison {i+1}/{len(param_combinations)} ---")
        print(f"LR: {lr}, Hidden: {hidden_size}, Batch: {batch_size}")
        
        # PART A : on créer les dataloader (train+val), le mlp et les fonctions utiles 
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        model = ShallowMLP(input_size, hidden_size, output_size).to(device)
        loss_fn = nn.CrossEntropyLoss() # ATTENTION => verifier si on fait le armax ou bien en convertit en float
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        
        train_losses = []
        val_accuracies = []
        
        # PART B : on fait l'entrainement en fonction du nombre d epoch qu on a 
        for epoch in range(epochs):
            # entraînement
            train_loss = train_epoch(model, train_loader, loss_fn, optimizer) # on fait une passe complete sur les données d'entrainement 
            train_losses.append(train_loss)
            
            # validation
            val_accuracy, _ = evaluate_model(model, val_loader, loss_fn) # on calcule la précision sur les données de validation 
            val_accuracies.append(val_accuracy)
            
            print(f"  Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Acc={val_accuracy:.4f}")
        
        # STEP C : on selectionne le meilleure modele (donc la combi de params) sur la validation 
        final_val_accuracy = max(val_accuracies)
        print(f"  → Meilleure accuracy validation: {final_val_accuracy:.4f}")
        
        # save les résultats => A REVOIR 
        all_results.append({
            'lr': lr,
            'hidden_size': hidden_size,
            'batch_size': batch_size,
            'val_accuracy': final_val_accuracy,
            'train_losses': train_losses,
            'val_accuracies': val_accuracies
        })
        
        # update des meilleurs paramètres
        if final_val_accuracy > best_accuracy:
            best_accuracy = final_val_accuracy
            best_params = {'lr': lr, 'hidden_size': hidden_size, 'batch_size': batch_size}
            best_model = model
    
    
    # =========================================================================
    # ANALYSE DES RÉSULTATS ET INFLUENCE DES HYPERPARAMÈTRES
    # =========================================================================
    print("\n" + "=" * 60)
    print("ANALYSE DES RÉSULTATS")
    print("=" * 60)
    
    # Affichage de tous les résultats
    print("\nRésultats détaillés:")
    for i, result in enumerate(all_results):
        print(f"{i+1}. LR={result['lr']}, Hidden={result['hidden_size']}, "
              f"Batch={result['batch_size']} → Acc={result['val_accuracy']:.4f}")
    
    # Meilleure combinaison
    print(f"\n★ MEILLEURE COMBINAISON ★")
    print(f"Learning Rate: {best_params['lr']}")
    print(f"Hidden Size: {best_params['hidden_size']}")
    print(f"Batch Size: {best_params['batch_size']}")
    print(f"Validation Accuracy: {best_accuracy:.4f}")
    
    # Analyse de l'influence de chaque hyperparamètre
    print(f"\n--- INFLUENCE DES HYPERPARAMÈTRES ---")
    
    # Influence du learning rate
    lr_results = {}
    for result in all_results:
        lr = result['lr']
        if lr not in lr_results:
            lr_results[lr] = []
        lr_results[lr].append(result['val_accuracy'])
    
    print("Influence du Learning Rate:")
    for lr, accs in lr_results.items():
        print(f"  η={lr}: Accuracy moyenne={np.mean(accs):.4f}")
    
    # Influence de la hidden size
    hidden_results = {}
    for result in all_results:
        hidden = result['hidden_size']
        if hidden not in hidden_results:
            hidden_results[hidden] = []
        hidden_results[hidden].append(result['val_accuracy'])
    
    print("Influence de la Hidden Size:")
    for hidden, accs in hidden_results.items():
        print(f"  Hidden={hidden}: Accuracy moyenne={np.mean(accs):.4f}")
    
    # Influence du batch size
    batch_results = {}
    for result in all_results:
        batch = result['batch_size']
        if batch not in batch_results:
            batch_results[batch] = []
        batch_results[batch].append(result['val_accuracy'])
    
    print("Influence du Batch Size:")
    for batch, accs in batch_results.items():
        print(f"  Batch={batch}: Accuracy moyenne={np.mean(accs):.4f}")
    
    # =========================================================================
    # ÉVALUATION FINALE SUR LE TEST SET
    # =========================================================================
    print("\n" + "=" * 60)
    print("ÉVALUATION FINALE SUR LE TEST SET")
    print("=" * 60)
    
    test_loader = DataLoader(test_dataset, batch_size=best_params['batch_size'], shuffle=False)
    test_accuracy, test_loss = evaluate_model(best_model, test_loader, nn.CrossEntropyLoss())
    
    print(f"Accuracy finale sur le test set: {test_accuracy:.4f}")
    print(f"Perte finale sur le test set: {test_loss:.4f}")
    
    return best_params, best_accuracy, test_accuracy, all_results

# =============================================================================
# EXÉCUTION PRINCIPALE
# =============================================================================
if __name__ == '__main__':
    best_params, val_accuracy, test_accuracy, all_results = hyperparameter_search()
    