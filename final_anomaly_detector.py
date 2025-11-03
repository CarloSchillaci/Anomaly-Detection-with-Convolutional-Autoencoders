
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, \
    average_precision_score, roc_curve, precision_recall_curve, auc
import matplotlib.pyplot as plt
import os




CONFIG =   {
        "name": "feedforward_deep",
        "bottleneck_dim": 64,
        "dropout_rate": 0.2,
        "lr": 0.001,
        "epochs": 150,
        "batch_size": 256,
        "patience": 25,
        "val_split": 0.15,
        "loss_function": "huber"
    }


# --- Multiple Configurations to Test ---


CONFIGS_TO_TEST = [{
        "name": "compact_cae",
        "bottleneck_dim": 64,
        "dropout_rate": 0.2,
        "lr": 0.001,
        "epochs": 50,
        "batch_size": 256,
        "patience": 25,
        "val_split": 0.15,
        "loss_function": "bce"  # Binary Cross Entropy
    },
    {
        "name": "deeper_network",
        "bottleneck_dim": 32,
        "dropout_rate": 0.3,
        "lr": 0.01,
        "epochs": 50,
        "batch_size": 128,
        "patience": 20,
        "val_split": 0.15,
        "loss_function": "huber"  # Huber loss
    },
    {
        "name": "wide_shallow",
        "bottleneck_dim": 128,
        "dropout_rate": 0.1,
        "lr": 0.005,
        "epochs": 50,
        "batch_size": 512,
        "patience": 30,
        "val_split": 0.15,
        "loss_function": "mse"
    },
    {
        "name": "feedforward_deep",
        "bottleneck_dim": 64,
        "dropout_rate": 0.2,
        "lr": 0.001,
        "epochs": 150,
        "batch_size": 256,
        "patience": 25,
        "val_split": 0.15,
        "loss_function": "huber"
    }
]

# --- Model Factory Function ---
def get_model_from_config(config):
    if "feedforward" in config["name"]:
        return FeedforwardAutoencoder(
            input_dim=784,
            bottleneck_dim=config["bottleneck_dim"],
            dropout_rate=config["dropout_rate"]
        )
    else:
        return ImprovedCAE(
            bottleneck_dim=config["bottleneck_dim"],
            dropout_rate=config["dropout_rate"]
        )



# --- Data Loading  ---
def load_and_prepare_data():
    """Loads MNIST data, normalizes, and splits it correctly"""
    mnist = np.load('MNIST.npz')
    x_train, y_train = mnist['train_data'], mnist['train_labels']
    x_test, y_test = mnist['test_data'], mnist['test_labels']

    # Convert to integer labels
    if len(y_train.shape) > 1 and y_train.shape[1] > 1:
        y_train = np.argmax(y_train, axis=1)
        y_test = np.argmax(y_test, axis=1)

    # Normalize before reshaping
    if x_train.max() > 1.0:
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0

    # Correct splitting logic
    train_normal = x_train[(y_train != 4) & (y_train != 8)]
    test_normal = x_test[(y_test != 4) & (y_test != 8)]
    test_anomaly_8 = x_test[y_test == 8]
    test_anomaly_4 = x_test[y_test == 4]

    print("Data shapes:")
    print(f"  Train (normal): {train_normal.shape}")
    print(f"  Test (normal):  {test_normal.shape}")
    print(f"  Anomaly (8):    {test_anomaly_8.shape}")
    print(f"  Anomaly (4):    {test_anomaly_4.shape}")

    return train_normal, test_normal, test_anomaly_8, test_anomaly_4

# Feedforward Autoencoder definition
class FeedforwardAutoencoder(nn.Module):
    def __init__(self, bottleneck_dim, dropout_rate, input_dim = 784):
        super(FeedforwardAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, bottleneck_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# --- Improved Model with Multiple Architectures ---
class ImprovedCAE(nn.Module):
    """Enhanced convolutional autoencoder"""

    def __init__(self, latent_dim=64, dropout_rate=0.3, architecture="standard"):
        super(ImprovedCAE, self).__init__()

        if architecture == "standard":
            # Your original architecture
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, stride=2),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, stride=2),
                nn.BatchNorm2d(64),
                nn.Dropout(dropout_rate)
            )
            self.fc1 = nn.Linear(64 * 7 * 7, latent_dim)
            self.fc2 = nn.Linear(latent_dim, 64 * 7 * 7)

        elif architecture == "deeper":
            # Deeper architecture
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
                nn.LeakyReLU(0.2),
                nn.MaxPool2d(2, stride=2),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
                nn.LeakyReLU(0.2),
                nn.MaxPool2d(2, stride=2),
                nn.BatchNorm2d(64),
                nn.Dropout(dropout_rate)
            )
            self.fc1 = nn.Linear(64 * 7 * 7, latent_dim)
            self.fc2 = nn.Linear(latent_dim, 64 * 7 * 7)

        elif architecture == "wide":
            # Wider but shallower
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, stride=2),
                nn.BatchNorm2d(64),
                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, stride=2),
                nn.BatchNorm2d(128),
                nn.Dropout(dropout_rate)
            )
            self.fc1 = nn.Linear(128 * 7 * 7, latent_dim)
            self.fc2 = nn.Linear(latent_dim, 128 * 7 * 7)

        # Decoder (adapts to encoder)
        if architecture == "wide":
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(64),
                nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1),
                nn.Sigmoid()
            )
        else:
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(32),
                nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(16),
                nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1),
                nn.Sigmoid()
            )

        self.architecture = architecture

    def forward(self, x):
        x = x.view(-1, 1, 28, 28)
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        z = self.fc1(x)
        x = self.fc2(z)

        if self.architecture == "wide":
            x = x.view(-1, 128, 7, 7)
        else:
            x = x.view(-1, 64, 7, 7)

        x = self.decoder(x)
        return x.view(x.size(0), -1)


# --- Improved Loss Functions ---
def get_loss_function(loss_name):
    if loss_name == "mse":
        return nn.MSELoss()
    elif loss_name == "bce":
        return nn.BCELoss()
    elif loss_name == "huber":
        return nn.SmoothL1Loss()
    else:
        return nn.MSELoss()


# --- Enhanced Evaluation ---
def evaluate_anomaly_detection_enhanced(normal_errors, anomaly_errors):
    """Enhanced evaluation with multiple threshold strategies"""

    # Combine errors and create labels
    errors = np.concatenate([normal_errors, anomaly_errors])
    labels = np.concatenate([
        np.zeros_like(normal_errors),
        np.ones_like(anomaly_errors)
    ])

    # Calculate comprehensive metrics
    auc = roc_auc_score(labels, errors)
    avg_precision = average_precision_score(labels, errors)

    # Multiple threshold strategies
    precision, recall, thresholds = precision_recall_curve(labels, errors)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)

    # 1. Best F1 threshold
    best_f1_idx = np.nanargmax(f1_scores)
    best_f1_threshold = thresholds[best_f1_idx] if best_f1_idx < len(thresholds) else thresholds[-1]

    # 2. Percentile-based threshold (95th percentile of normal errors)
    percentile_threshold = np.percentile(normal_errors, 95)

    # 3. Balanced threshold (precision ≈ recall)
    balance_diff = np.abs(precision - recall)
    balanced_idx = np.nanargmin(balance_diff)
    balanced_threshold = thresholds[balanced_idx] if balanced_idx < len(thresholds) else thresholds[-1]

    # Evaluate all thresholds
    thresholds_to_test = {
        'f1_optimal': best_f1_threshold,
        'percentile_95': percentile_threshold,
        'balanced': balanced_threshold
    }

    results = {'auc': auc, 'avg_precision': avg_precision}

    for thresh_name, thresh_val in thresholds_to_test.items():
        preds = (errors > thresh_val).astype(int)
        f1 = f1_score(labels, preds)
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)

        results[f'{thresh_name}_f1'] = f1
        results[f'{thresh_name}_precision'] = prec
        results[f'{thresh_name}_recall'] = rec
        results[f'{thresh_name}_threshold'] = thresh_val

    return results


# --- Training Function (Enhanced) ---

def train_model_enhanced(model, train_data, config, device, test_anomaly_8=None):
    """Enhanced training with different loss functions"""



    val_size = int(len(train_data) * config["val_split"])
    train_size = len(train_data) - val_size
    train_subset, val_subset = random_split(train_data, [train_size, val_size])

    train_loader = DataLoader(train_subset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"], shuffle=False)

    optimizer = optim.Adam(model.parameters(), lr=config["lr"], weight_decay=1e-5)
    loss_fn = get_loss_function(config["loss_function"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=8)

    best_val_loss = float('inf')
    best_epoch = -1
    epochs_no_improve = 0
    train_losses = []
    val_losses = []
    anomaly_losses = []  # Track anomaly loss during training

    print(f"\nTraining {config['name']} with {config['loss_function']} loss...")

    for epoch in range(config["epochs"]):
        model.train()
        total_train_loss = 0
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)

            if config.get("add_noise", False):
                batch = batch + torch.randn_like(batch) * 0.01

            loss = loss_fn(recon, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item() * batch.size(0)

        avg_train_loss = total_train_loss / len(train_loader.dataset)
        train_losses.append(avg_train_loss)

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                recon = model(batch)
                loss = loss_fn(recon, batch)
                total_val_loss += loss.item() * batch.size(0)

        avg_val_loss = total_val_loss / len(val_loader.dataset)
        val_losses.append(avg_val_loss)
        scheduler.step(avg_val_loss)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch + 1}/{config['epochs']} | LR: {current_lr:.6f} | "
              f"Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f}")

        # Calculate anomaly loss if anomaly data is provided
        if test_anomaly_8 is not None:
            anomaly_data = torch.tensor(test_anomaly_8[:500], dtype=torch.float32).to(device)
            with torch.no_grad():
                recon_anomaly = model(anomaly_data)
                anomaly_loss = loss_fn(recon_anomaly, anomaly_data).item()
            anomaly_losses.append(anomaly_loss)
            print(f"Epoch {epoch + 1}/{config['epochs']} | "
                  f"Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f} | Anomaly: {anomaly_loss:.6f}")
        else:
            print(f"Epoch {epoch + 1}/{config['epochs']} | "
                  f"Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            epochs_no_improve = 0
            torch.save(model.state_dict(), f'best_model_{config["name"]}.pth')
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= config["patience"]:
            print(f"Early stopping at epoch {epoch + 1} (Best Epoch: {best_epoch})")
            break

    model.load_state_dict(torch.load(f'best_model_{config["name"]}.pth'))
    print(f"Training {config['name']} complete.")
    return model, train_losses, val_losses, anomaly_losses



# --- Reconstruction Error Calculation ---
def get_reconstruction_errors(model, data, device):
    """Calculate reconstruction errors"""
    model.eval()
    data_tensor = torch.tensor(data, dtype=torch.float32).to(device)
    dataloader = DataLoader(data_tensor, batch_size=512, shuffle=False)

    errors = []
    with torch.no_grad():
        for batch in dataloader:
            recon = model(batch)
            batch_errors = ((recon - batch) ** 2).mean(dim=1).cpu().numpy()
            errors.extend(batch_errors)
    return np.array(errors)


# --- Execution for experimenting different configurations ---
def experiments():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    train_normal, test_normal, test_anomaly_8, test_anomaly_4 = load_and_prepare_data()
    train_dataset = TensorDataset(torch.tensor(train_normal, dtype=torch.float32))


    all_results = {}

    # Test each configuration
    for config in CONFIGS_TO_TEST:
        print(f"\n{'=' * 60}")
        print(f"Testing Configuration: {config['name']}")
        print(f"{'=' * 60}")

        # Choose architecture based on config
        if "deeper" in config["name"]:
            arch = "deeper"
        elif "wide" in config["name"]:
            arch = "wide"
        else:
            arch = "standard"

        # Initialize model
        model = get_model_from_config(config).to(device)

        # Train model
        model = train_model_enhanced(model, train_dataset, config, device)

        # Evaluate on development set
        print(f"\nEvaluating {config['name']} on development set...")
        normal_errors = get_reconstruction_errors(model, test_normal, device)
        anomaly_errors = get_reconstruction_errors(model, test_anomaly_8, device)

        results = evaluate_anomaly_detection_enhanced(normal_errors, anomaly_errors)
        all_results[config['name']] = results

        print(f"Results for {config['name']}:")
        print(f"  AUC: {results['auc']:.4f}")
        print(f"  Avg Precision: {results['avg_precision']:.4f}")
        print(f"  F1 (optimal): {results['f1_optimal_f1']:.4f}")
        print(f"  F1 (95th percentile): {results['percentile_95_f1']:.4f}")
        print(f"  F1 (balanced): {results['balanced_f1']:.4f}")



    # Save comprehensive report
    with open('enhanced_results_report.txt', 'w') as f:
        f.write("Enhanced Anomaly Detection Results\n")
        f.write("=" * 50 + "\n\n")

        f.write("All Configuration Results (Development Set):\n")
        for config_name, results in all_results.items():
            f.write(f"\n{config_name}:\n")
            f.write(f"  AUC: {results['auc']:.4f}\n")
            f.write(f"  Avg Precision: {results['avg_precision']:.4f}\n")
            f.write(f"  F1 (optimal): {results['f1_optimal_f1']:.4f}\n")
            f.write(f"  F1 (percentile): {results['percentile_95_f1']:.4f}\n")


    print(f"\nReport saved to 'enhanced_results_report.txt'")


def plot_reconstructions(model, data_normal, data_anomaly, device, title_suffix="", save_name=None):
    """Plot and save reconstruction examples"""
    model.eval()
    fig, axes = plt.subplots(4, 5, figsize=(12, 6))

    with torch.no_grad():
        # Pick a few examples
        samples = torch.tensor(np.concatenate([data_normal[:5], data_anomaly[:5]]), dtype=torch.float32).to(device)
        recons = model(samples).cpu().view(-1, 28, 28).numpy()
        samples = samples.cpu().view(-1, 28, 28).numpy()

        for i in range(10):
            row = 0 if i < 5 else 2  # First row for normal originals, third row for anomaly originals
            col = i % 5

            # Original images
            axes[row, col].imshow(samples[i], cmap="gray")
            axes[row, col].set_title("Normal" if i < 5 else "Anomaly")
            axes[row, col].axis("off")

            # Reconstructed images
            axes[row + 1, col].imshow(recons[i], cmap="gray")
            axes[row + 1, col].set_title("Reconstructed")
            axes[row + 1, col].axis("off")

    plt.suptitle(f"Reconstructions {title_suffix}")
    plt.tight_layout()

    # Save the plot
    results_dir = "results"
    if save_name is None:
        save_name = f"reconstructions{title_suffix.replace(' ', '_').replace('(', '').replace(')', '')}.png"

    save_path = os.path.join(results_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved reconstruction plot to: {save_path}")

    # Optionally still show the plot
    # plt.show()
    plt.close()  # Close to free memory


def plot_reconstruction_errors(errors_normal, errors_anomaly, title="Reconstruction Error Distribution",
                               save_name=None):
    results_dir = "results"
    """Plot and save reconstruction error histograms"""
    plt.figure(figsize=(10, 6))

    plt.hist(errors_normal, bins=50, alpha=0.6, label=f'Normal (n={len(errors_normal)})', color='blue')
    plt.hist(errors_anomaly, bins=50, alpha=0.6, label=f'Anomaly (n={len(errors_anomaly)})', color='red')

    plt.title(title)
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Add some statistics as text
    plt.axvline(np.mean(errors_normal), color='blue', linestyle='--', alpha=0.8,
                label=f'Normal Mean: {np.mean(errors_normal):.4f}')
    plt.axvline(np.mean(errors_anomaly), color='red', linestyle='--', alpha=0.8,
                label=f'Anomaly Mean: {np.mean(errors_anomaly):.4f}')

    plt.tight_layout()

    # Save the plot

    if save_name is None:
        save_name = f"error_distribution_{title.replace(' ', '_').lower()}.png"

    save_path = os.path.join(results_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved error distribution plot to: {save_path}")

    # plt.show()
    plt.close()


def plot_pr_roc_curves(labels, errors, title_prefix="", save_name=None):
    """Plot and save ROC and PR curves"""
    fpr, tpr, _ = roc_curve(labels, errors)
    prec, rec, _ = precision_recall_curve(labels, errors)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ROC Curve
    roc_auc = auc(fpr, tpr)
    ax1.plot(fpr, tpr, linewidth=2, label=f'AUC = {roc_auc:.4f}')
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax1.set_title(f'{title_prefix} ROC Curve')
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # PR Curve
    pr_auc = auc(rec, prec)
    ax2.plot(rec, prec, linewidth=2, label=f'AP = {pr_auc:.4f}')
    ax2.set_title(f'{title_prefix} Precision-Recall Curve')
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save the plot
    results_dir = "results"
    if save_name is None:
        save_name = f"roc_pr_curves_{title_prefix.replace(' ', '_').lower()}.png"

    save_path = os.path.join(results_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved ROC/PR curves to: {save_path}")

    # plt.show()
    plt.close()


def plot_training_curves(train_losses, val_losses, anomaly_losses,config_name, save_name=None):
    """Plot and save training/validation loss curves"""
    plt.figure(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)

    if anomaly_losses:
        plt.plot(epochs, anomaly_losses, 'g-', label='Anomaly Loss', linewidth=2)

    plt.title(f'Training History | Model: {config_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    min_val_idx = np.argmin(val_losses)
    plt.axvline(x=min_val_idx + 1, color='red', linestyle='--', alpha=0.7,
                label=f'Min Val Loss (Epoch {min_val_idx + 1})')
    plt.legend()

    plt.tight_layout()

    results_dir = "results"
    if save_name is None:
        save_name = f"training_curves_{config_name.replace(' ', '_').lower()}.png"

    save_path = os.path.join(results_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved training curves to: {save_path}")
    plt.close()


def plot_comparison_results(all_results, save_name=None):
    """Plot comparison of different model configurations"""
    config_names = list(all_results.keys())
    metrics = ['auc', 'avg_precision', 'f1_optimal_f1', 'percentile_95_f1', 'balanced_f1']
    metric_labels = ['AUC', 'Avg Precision', 'F1 (Optimal)', 'F1 (95th %ile)', 'F1 (Balanced)']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        values = [all_results[config][metric] for config in config_names]

        bars = axes[i].bar(config_names, values, alpha=0.7)
        axes[i].set_title(label)
        axes[i].set_ylabel('Score')
        axes[i].tick_params(axis='x', rotation=45)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f'{value:.3f}', ha='center', va='bottom')

    # Remove the empty subplot
    axes[-1].remove()

    plt.suptitle('Model Configuration Comparison', fontsize=16)
    plt.tight_layout()

    # Save the plot
    results_dir = "results"
    if save_name is None:
        save_name = "model_comparison.png"

    save_path = os.path.join(results_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved model comparison to: {save_path}")

    # plt.show()
    plt.close()


# Modified training function that returns losses for plotting
def train_model_enhanced_with_plotting(model, train_data, config, device):
    """Enhanced training with plotting capability"""
    val_size = int(len(train_data) * config["val_split"])
    train_size = len(train_data) - val_size
    train_subset, val_subset = random_split(train_data, [train_size, val_size])

    train_loader = DataLoader(train_subset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"], shuffle=False)

    optimizer = optim.Adam(model.parameters(), lr=config["lr"], weight_decay=1e-5)
    loss_fn = get_loss_function(config["loss_function"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=8)

    best_val_loss = float('inf')
    epochs_no_improve = 0
    train_losses = []
    val_losses = []

    print(f"\nTraining {config['name']} with {config['loss_function']} loss...")

    for epoch in range(config["epochs"]):
        # Training
        model.train()
        total_train_loss = 0
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)

            if config.get("add_noise", False):
                batch = batch + torch.randn_like(batch) * 0.01

            loss = loss_fn(recon, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item() * batch.size(0)

        avg_train_loss = total_train_loss / len(train_loader.dataset)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                recon = model(batch)
                loss = loss_fn(recon, batch)
                total_val_loss += loss.item() * batch.size(0)

        avg_val_loss = total_val_loss / len(val_loader.dataset)
        val_losses.append(avg_val_loss)
        scheduler.step(avg_val_loss)


        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), f'best_model_{config["name"]}.pth')
        else:
            epochs_no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{config['epochs']} | "
                  f"Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f}")

        if epochs_no_improve >= config["patience"]:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    # Load best model
    model.load_state_dict(torch.load(f'best_model_{config["name"]}.pth'))

    # Plot and save training curves
    plot_training_curves(train_losses, val_losses, config["name"])

    print(f"Training {config['name']} complete.")
    return model, train_losses, val_losses


def train_and_evaluate_best_model_with_plotting():
    """Modified main function that saves all plots"""
    # Load data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_normal, test_normal, test_anomaly_8, test_anomaly_4 = load_and_prepare_data()
    train_dataset = TensorDataset(torch.tensor(train_normal, dtype=torch.float32))

    # Initialize model (uncomment based on if you use convolutional or feed-forward)
    #model = ImprovedCAE(
    #   latent_dim=CONFIG["bottleneck_dim"],
    #   dropout_rate=CONFIG["dropout_rate"],
    #   architecture="deeper"
    #).to(device)

    model = FeedforwardAutoencoder(
                                   bottleneck_dim=CONFIG["bottleneck_dim"],
                                   dropout_rate=CONFIG["dropout_rate"],

       ).to(device)

    # Train model
    model, train_losses, val_losses, anomaly_losses = train_model_enhanced(
        model, train_dataset, CONFIG, device, test_anomaly_8
    )

    # Evaluate on development set (test/rest and test/8)
    normal_errors_dev = get_reconstruction_errors(model, test_normal, device)
    anomaly_errors_dev = get_reconstruction_errors(model, test_anomaly_8, device)

    dev_results = evaluate_anomaly_detection_enhanced(normal_errors_dev, anomaly_errors_dev)
    print(f"Development Set Results (Digit 8 as Anomaly):")
    print(f"  AUC: {dev_results['auc']:.4f}")
    print(f"  Avg Precision: {dev_results['avg_precision']:.4f}")
    print(f"  F1 (optimal): {dev_results['f1_optimal_f1']:.4f}")
    print(f"  F1 (95th percentile): {dev_results['percentile_95_f1']:.4f}")
    print(f"  F1 (balanced): {dev_results['balanced_f1']:.4f}")

    # Save development set plots
    plot_reconstructions(model, test_normal, test_anomaly_8, device,
                         title_suffix="(Development Set - Digit 8 Anomalies)",
                         save_name="dev_reconstructions_digit8.png")

    plot_reconstruction_errors(normal_errors_dev, anomaly_errors_dev,
                               title="Development Set Error Distribution (Digit 8)",
                               save_name="dev_errors_digit8.png")

    plot_pr_roc_curves(
        labels=np.concatenate([np.zeros_like(normal_errors_dev), np.ones_like(anomaly_errors_dev)]),
        errors=np.concatenate([normal_errors_dev, anomaly_errors_dev]),
        title_prefix="Development Set (Digit 8)",
        save_name="dev_curves_digit8.png"
    )

    # Evaluate on test set (test/4 as Anomaly)
    normal_errors_test = get_reconstruction_errors(model, test_normal, device)
    anomaly_errors_test = get_reconstruction_errors(model, test_anomaly_4, device)

    test_results = evaluate_anomaly_detection_enhanced(normal_errors_test, anomaly_errors_test)
    print(f"\nTest Set Results (Digit 4 as Anomaly):")
    print(f"  AUC: {test_results['auc']:.4f}")
    print(f"  Average Precision: {test_results['avg_precision']:.4f}")
    print(
        f"  Best F1 Score: {max(test_results['f1_optimal_f1'], test_results['percentile_95_f1'], test_results['balanced_f1']):.4f}")

    # Save test set plots
    plot_reconstructions(model, test_normal, test_anomaly_4, device,
                         title_suffix="(Test Set - Digit 4 Anomalies)",
                         save_name="test_reconstructions_digit4.png")

    plot_reconstruction_errors(normal_errors_test, anomaly_errors_test,
                               title="Test Set Error Distribution (Digit 4)",
                               save_name="test_errors_digit4.png")

    plot_pr_roc_curves(
        labels=np.concatenate([np.zeros_like(normal_errors_test), np.ones_like(anomaly_errors_test)]),
        errors=np.concatenate([normal_errors_test, anomaly_errors_test]),
        title_prefix="Test Set (Digit 4)",
        save_name="test_curves_digit4.png"
    )

    plot_training_curves(train_losses, val_losses, anomaly_losses, CONFIG['name'])

    # Save final report
    with open('results/final_results_report.txt', 'w') as f:
        f.write("Anomaly Detection Final Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Best Model: {CONFIG['name']}\n")
        f.write(f"Architecture: deeper network\n")
        f.write(f"Parameters:\n")
        f.write(f"  Latent Dim: {CONFIG['bottleneck_dim']}\n")
        f.write(f"  Dropout: {CONFIG['dropout_rate']}\n")
        f.write(f"  Learning Rate: {CONFIG['lr']}\n")
        f.write(f"  Loss Function: {CONFIG['loss_function']}\n\n")

        f.write(f"Development Results (Digit 8 as Anomaly):\n")
        f.write(f"  AUC: {dev_results['auc']:.4f}\n")
        f.write(f"  Avg Precision: {dev_results['avg_precision']:.4f}\n")
        f.write(f"  F1 (optimal): {dev_results['f1_optimal_f1']:.4f}\n")
        f.write(f"  F1 (95th percentile): {dev_results['percentile_95_f1']:.4f}\n")
        f.write(f"  F1 (balanced): {dev_results['balanced_f1']:.4f}\n\n")

        f.write(f"Test Results (Digit 4 as Anomaly):\n")
        f.write(f"  AUC: {test_results['auc']:.4f}\n")
        f.write(f"  Average Precision: {test_results['avg_precision']:.4f}\n")
        f.write(f"  F1 (optimal): {test_results['f1_optimal_f1']:.4f}\n")
        f.write(f"  F1 (95th percentile): {test_results['percentile_95_f1']:.4f}\n")
        f.write(f"  F1 (balanced): {test_results['balanced_f1']:.4f}\n")
        f.write(
            f"  Best F1 Score: {max(test_results['f1_optimal_f1'], test_results['percentile_95_f1'], test_results['balanced_f1']):.4f}\n")

    print(f"Report saved to 'results/final_results_report.txt'")
    print(f"All plots saved to 'results/' directory")

if __name__ == '__main__':
    train_and_evaluate_best_model_with_plotting()