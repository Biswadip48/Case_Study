"""
Self-Pruning Neural Network on CIFAR-10
========================================
Tredence AI Engineering Intern Case Study Solution

This script implements:
  1. PrunableLinear — a custom linear layer with learnable gate parameters
  2. SelfPruningNet  — a feed-forward classifier built with PrunableLinear layers
  3. Sparsity-regularised training loop using: Total Loss = CE + lambda * L1(gates)
  4. Evaluation: test accuracy + sparsity level for multiple lambda values
  5. Matplotlib plot of final gate value distribution
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Part 1: PrunableLinear Layer
# ──────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that learns to prune its own weights.

    For each weight w_ij, a companion learnable scalar gate_score g_ij is
    maintained.  During the forward pass:
        gates        = sigmoid(gate_scores)           # maps R -> (0, 1)
        pruned_weights = weight * gates               # element-wise mask
        output       = input @ pruned_weights.T + bias

    When a gate value collapses to ~0 the corresponding weight is effectively
    removed from the network.  The L1 regularisation on gate values (added in
    the training loop) is what pushes gates toward exactly zero.

    Gradients flow through both `weight` and `gate_scores` automatically
    because all operations (sigmoid, multiplication, linear) are differentiable.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight and bias (same init as nn.Linear)
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.bias = nn.Parameter(
            torch.zeros(out_features)
        )

        # Gate scores: one scalar per weight, initialised near 0.5 after sigmoid
        # (i.e. raw value 0 → sigmoid(0) = 0.5, so we start at 50% open gates)
        self.gate_scores = nn.Parameter(
            torch.zeros(out_features, in_features)
        )

        # Kaiming uniform init for weights (same as nn.Linear default)
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: turn raw gate scores into probabilities in (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: mask weights with gates (element-wise)
        pruned_weights = self.weight * gates

        # Step 3: standard linear operation using masked weights
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (after sigmoid) as a detached tensor."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of gate values for this layer (always positive, encourages 0)."""
        return torch.sigmoid(self.gate_scores).sum()


# ──────────────────────────────────────────────────────────────────────────────
# Feed-forward network using PrunableLinear layers
# ──────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Three-hidden-layer feed-forward network for CIFAR-10 (10 classes).
    Input: 32×32×3 = 3072 features (flattened).
    Architecture: 3072 → 512 → 256 → 128 → 10
    All linear layers are PrunableLinear.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512,  256)
        self.fc3 = PrunableLinear(256,  128)
        self.fc4 = PrunableLinear(128,   10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          # flatten
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x                            # raw logits for CrossEntropyLoss

    def prunable_layers(self):
        """Yield all PrunableLinear layers in this model."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def total_sparsity_loss(self) -> torch.Tensor:
        """Sum of L1 gate norms across all prunable layers."""
        return sum(layer.sparsity_loss() for layer in self.prunable_layers())

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Fraction of weights whose gate value is below `threshold`.
        A gate < threshold means that weight is effectively pruned.
        """
        all_gates = torch.cat(
            [layer.get_gates().flatten() for layer in self.prunable_layers()]
        )
        pruned = (all_gates < threshold).sum().item()
        total  = all_gates.numel()
        return pruned / total * 100.0

    def all_gate_values(self) -> np.ndarray:
        """Return all gate values as a flat numpy array (for histogram)."""
        all_gates = torch.cat(
            [layer.get_gates().flatten() for layer in self.prunable_layers()]
        )
        return all_gates.numpy()


# ──────────────────────────────────────────────────────────────────────────────
# Part 3: Data loading, training loop, and evaluation
# ──────────────────────────────────────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128):
    """Download CIFAR-10 and return train/test DataLoaders."""
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True,  download=True, transform=transform_train)
    test_set  = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=256,
                              shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, lam, device):
    """Run one training epoch. Returns average total loss."""
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        logits = model(images)

        # Classification loss
        ce_loss = F.cross_entropy(logits, labels)

        # Sparsity regularisation: lambda * L1(all gate values)
        sp_loss = model.total_sparsity_loss()

        loss = ce_loss + lam * sp_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    """Return accuracy (%) on the given DataLoader."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return correct / total * 100.0


def run_experiment(lam: float, epochs: int, train_loader, test_loader, device):
    """Train a model with a specific lambda and return (test_acc, sparsity, model)."""
    print(f"\n{'='*55}")
    print(f"  Lambda = {lam}  |  Epochs = {epochs}")
    print(f"{'='*55}")

    model = SelfPruningNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, optimizer, lam, device)
        scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            acc = evaluate(model, test_loader, device)
            sp  = model.sparsity_level()
            print(f"  Epoch {epoch:3d}/{epochs}  |  Loss={avg_loss:.4f}"
                  f"  |  TestAcc={acc:.2f}%  |  Sparsity={sp:.1f}%")

    final_acc     = evaluate(model, test_loader, device)
    final_sparsity = model.sparsity_level()
    print(f"\n  Final  =>  Test Accuracy: {final_acc:.2f}%  |"
          f"  Sparsity: {final_sparsity:.1f}%")
    return final_acc, final_sparsity, model


def plot_gate_distribution(model, lam: float, save_path: str = "gate_distribution.png"):
    """
    Plot the distribution of all gate values for a trained model.
    A successful pruning shows a large spike at 0 and a cluster away from 0.
    """
    gates = model.all_gate_values()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gates, bins=100, color='steelblue', edgecolor='none', alpha=0.85)
    ax.set_xlabel("Gate value (sigmoid output)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Gate Value Distribution  (λ = {lam})", fontsize=13)
    ax.axvline(x=0.01, color='red', linestyle='--', linewidth=1.2,
               label='Prune threshold (0.01)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Gate distribution plot saved → {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    EPOCHS     = 25          # Increase to 50+ for best results
    BATCH_SIZE = 128
    LAMBDAS    = [1e-5, 1e-4, 1e-3]   # low, medium, high sparsity pressure

    train_loader, test_loader = get_cifar10_loaders(BATCH_SIZE)

    results = {}
    best_model = None
    best_lam   = LAMBDAS[0]

    for lam in LAMBDAS:
        acc, sparsity, model = run_experiment(
            lam, EPOCHS, train_loader, test_loader, device
        )
        results[lam] = {"accuracy": acc, "sparsity": sparsity, "model": model}
        # Track the best model (highest accuracy)
        if best_model is None or acc > results[best_lam]["accuracy"]:
            best_lam   = lam
            best_model = model

    # ── Summary table ────────────────────────────────────────────────────────
    print("\n\n" + "="*50)
    print("  RESULTS SUMMARY")
    print("="*50)
    print(f"  {'Lambda':<12} {'Test Acc (%)':>14} {'Sparsity (%)':>14}")
    print("  " + "-"*40)
    for lam, r in results.items():
        print(f"  {lam:<12} {r['accuracy']:>14.2f} {r['sparsity']:>14.1f}")
    print("="*50)

    # ── Gate distribution plot for best model ────────────────────────────────
    plot_gate_distribution(best_model, best_lam, "gate_distribution.png")
    print("\nDone.")
