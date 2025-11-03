"""
This script contains the experimental grid search used to find the optimal
hyperparameters for the anomaly detection model.

The final, cleaned-up version of the code, which uses the best-performing
model found here, is in 'final_anomaly_detector.py'.

This file is preserved to document the experimentation process.
"""
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset, random_split
# from sklearn.metrics import roc_auc_score, roc_curve
# import matplotlib.pyplot as plt

# # 1. Load and split data
# mnist = np.load('MNIST.npz')
# x_train, y_train = mnist['train_data'], mnist['train_labels']
# x_test, y_test = mnist['test_data'], mnist['test_labels']

# # Convert one-hot labels to class indices if needed
# if len(y_train.shape) > 1 and y_train.shape[1] > 1:
#     y_train = np.argmax(y_train, axis=1)
#     y_test = np.argmax(y_test, axis=1)

# # Normalize
# if x_train.max() > 1.0:
#     x_train = x_train / 255.0
#     x_test = x_test / 255.0

# # Flatten
# x_train = x_train.reshape(-1, 784)
# x_test = x_test.reshape(-1, 784)

# def split_data(x, y):
#     rest = x[(y != 4) & (y != 8)]
#     d8 = x[y == 8]
#     d4 = x[y == 4]
#     return rest, d8, d4

# train_rest, train_8, train_4 = split_data(x_train, y_train)
# test_rest, test_8, test_4 = split_data(x_test, y_test)

# print("train_rest shape:", train_rest.shape)
# print("test_rest shape:", test_rest.shape)
# print("test_8 shape:", test_8.shape)
# print("test_4 shape:", test_4.shape)
# print("Unique y_train:", np.unique(y_train))
# print("Unique y_test:", np.unique(y_test))
# print("train_rest min/max:", train_rest.min(), train_rest.max())
# print("test_8 min/max:", test_8.min(), test_8.max())

# # 2. Model: Convolutional Autoencoder (CAE)
# # This is much more effective for image data as it preserves spatial information.

# class ConvolutionalAutoEncoder(nn.Module):
#     def __init__(self, latent_dim=8, dropout_rate=0.2):
#         super(ConvolutionalAutoEncoder, self).__init__()
#         # Encoder
#         self.encoder = nn.Sequential(
#             # Input: (N, 1, 28, 28)
#             nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),  # -> (N, 16, 28, 28)
#             nn.ReLU(),
#             nn.MaxPool2d(2),  # -> (N, 16, 14, 14)
#             nn.Dropout(dropout_rate),
#             nn.Conv2d(16, 8, kernel_size=3, stride=1, padding=1), # -> (N, 8, 14, 14)
#             nn.ReLU(),
#             nn.MaxPool2d(2),  # -> (N, 8, 7, 7)
#         )
#         self.fc_encoder = nn.Linear(8 * 7 * 7, latent_dim)

#         # Decoder
#         self.fc_decoder = nn.Linear(latent_dim, 8 * 7 * 7)
#         self.decoder = nn.Sequential(
#             # Input: (N, 8, 7, 7)
#             nn.ConvTranspose2d(8, 16, kernel_size=2, stride=2), # -> (N, 16, 14, 14)
#             nn.ReLU(),
#             nn.Dropout(dropout_rate),
#             nn.ConvTranspose2d(16, 1, kernel_size=2, stride=2), # -> (N, 1, 28, 28)
#             nn.Sigmoid() # To ensure pixel values are between 0 and 1
#         )

#     def forward(self, x):
#         # Reshape flat input vector to a 2D image
#         x = x.view(-1, 1, 28, 28)

#         # Encode
#         x = self.encoder(x)
#         x = x.view(x.size(0), -1) # Flatten for linear layer
#         z = self.fc_encoder(x)

#         # Decode
#         x = self.fc_decoder(z)
#         x = x.view(-1, 8, 7, 7) # Reshape for convolutional layers
#         x = self.decoder(x)

#         # Flatten the output to match the input shape
#         return x.view(x.size(0), -1)


# def get_errors(model, data, device, score_type='mean'):
#     model.eval()
#     with torch.no_grad():
#         data = torch.tensor(data, dtype=torch.float32).to(device)
#         recon = model(data)
#         if score_type == 'mean':
#             errors = ((recon - data) ** 2).mean(dim=1).cpu().numpy()
#         elif score_type == 'sum':
#             errors = ((recon - data) ** 2).sum(dim=1).cpu().numpy()
#         else:
#             raise ValueError('score_type must be "mean" or "sum"')
#     return errors

# def plot_and_report(train_losses, val_losses, err_rest, err_8, auc, fpr, tpr, bottleneck_dim, dropout_rate, lr, score_type):
#     plt.figure()
#     plt.plot(train_losses, label='Train Loss')
#     plt.plot(val_losses, label='Val Loss')
#     plt.xlabel('Epoch')
#     plt.ylabel('MSE Loss')
#     plt.legend()
#     plt.title(f'Training and Validation Loss Curves\n(bottleneck={bottleneck_dim}, dropout={dropout_rate}, lr={lr}, score={score_type})')
#     plt.show()

#     plt.figure()
#     plt.hist(err_rest, bins=50, alpha=0.5, label='Normal (rest)')
#     plt.hist(err_8, bins=50, alpha=0.5, label='Anomaly (8)')
#     plt.legend()
#     plt.title(f'Reconstruction Error Distribution\n(bottleneck={bottleneck_dim}, dropout={dropout_rate}, lr={lr}, score={score_type})')
#     plt.show()

#     plt.figure()
#     plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})')
#     plt.plot([0, 1], [0, 1], 'k--')
#     plt.xlabel('False Positive Rate')
#     plt.ylabel('True Positive Rate')
#     plt.title(f'ROC Curve (rest vs 8)\n(bottleneck={bottleneck_dim}, dropout={dropout_rate}, lr={lr}, score={score_type})')
#     plt.legend()
#     plt.show()

# def show_reconstructions(model, data, device, n=5):
#     model.eval()
#     with torch.no_grad():
#         flat_data = torch.tensor(data[:n], dtype=torch.float32).to(device)
#         recon_flat = model(flat_data).cpu().numpy()

#         # Reshape data for plotting
#         data_img = data[:n].reshape(-1, 28, 28)
#         recon_img = recon_flat.reshape(-1, 28, 28)

#     for i in range(n):
#         plt.subplot(2, n, i+1)
#         plt.imshow(data_img[i], cmap='gray')
#         plt.axis('off')
#         plt.subplot(2, n, i+1+n)
#         plt.imshow(recon_img[i], cmap='gray')
#         plt.axis('off')
#     plt.suptitle("Top: Original, Bottom: Reconstruction")
#     plt.show()

# def run_experiment(bottleneck_dim, dropout_rate, lr, score_type, num_epochs=100, batch_size=128):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     train_rest_tensor = torch.tensor(train_rest, dtype=torch.float32)
#     val_size = int(0.1 * len(train_rest_tensor))
#     train_size = len(train_rest_tensor) - val_size
#     train_ds, val_ds = random_split(train_rest_tensor, [train_size, val_size], generator=torch.Generator().manual_seed(42))
#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
#     val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
#     model = ConvolutionalAutoEncoder(latent_dim=bottleneck_dim, dropout_rate=dropout_rate).to(device)
#     optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
#     loss_fn = nn.MSELoss()
#     train_losses, val_losses = [], []
#     for epoch in range(num_epochs):
#         model.train()
#         total_loss = 0
#         for batch in train_loader:
#             batch = batch[0].to(device)
#             out = model(batch)
#             loss = loss_fn(out, batch)
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#             total_loss += loss.item() * batch.size(0)
#         train_loss = total_loss / len(train_loader.dataset)
#         train_losses.append(train_loss)
#         # Validation
#         model.eval()
#         val_loss = 0
#         with torch.no_grad():
#             for batch in val_loader:
#                 batch = batch[0].to(device)
#                 out = model(batch)
#                 loss = loss_fn(out, batch)
#                 val_loss += loss.item() * batch.size(0)
#         val_loss = val_loss / len(val_loader.dataset)
#         val_losses.append(val_loss)
#     # Scoring
#     err_rest = get_errors(model, test_rest, device, score_type=score_type)
#     err_8 = get_errors(model, test_8, device, score_type=score_type)
#     labels = np.concatenate([np.zeros_like(err_rest), np.ones_like(err_8)])
#     scores = np.concatenate([err_rest, err_8])
#     auc = roc_auc_score(labels, scores)
#     fpr, tpr, _ = roc_curve(labels, scores)
#     print(f"[bottleneck={bottleneck_dim}, dropout={dropout_rate}, lr={lr}, score={score_type}] ROC AUC: {auc:.3f}")
#     plot_and_report(train_losses, val_losses, err_rest, err_8, auc, fpr, tpr, bottleneck_dim, dropout_rate, lr, score_type)
#     print("Normal (rest):")
#     show_reconstructions(model, test_rest, device)
#     print("Anomaly (8):")
#     show_reconstructions(model, test_8, device)
#     return auc, model

# # Grid search parameters - reduced for efficiency
# # With a CAE, score_type='mean' is sufficient and faster
# bottleneck_grid = [8, 16, 32]
# dropout_grid = [0.2, 0.4]
# lr_grid = [1e-3, 1e-4]
# score_type = 'mean' # Hardcoding for efficiency

# results = []
# best_auc = 0
# best_config = None
# best_model = None

# for bottleneck_dim in bottleneck_grid:
#     for dropout_rate in dropout_grid:
#         for lr in lr_grid:
#             auc, model = run_experiment(bottleneck_dim, dropout_rate, lr, score_type)
#             results.append((auc, bottleneck_dim, dropout_rate, lr, score_type))
#             if auc > best_auc:
#                 best_auc = auc
#                 best_config = (bottleneck_dim, dropout_rate, lr, score_type)
#                 best_model = model

# print("\nBest configuration:")
# print(f"Bottleneck: {best_config[0]}, Dropout: {best_config[1]}, LR: {best_config[2]}, Score: {best_config[3]}, AUC: {best_auc:.3f}")

# # Final evaluation on the held-out test_4 set with the best model
# print("\n--- Final Evaluation on test/4 ---")
# err_rest_final = get_errors(best_model, test_rest, torch.device('cuda' if torch.cuda.is_available() else 'cpu'), score_type=best_config[3])
# err_4_final = get_errors(best_model, test_4, torch.device('cuda' if torch.cuda.is_available() else 'cpu'), score_type=best_config[3])

# labels_final = np.concatenate([np.zeros_like(err_rest_final), np.ones_like(err_4_final)])
# scores_final = np.concatenate([err_rest_final, err_4_final])
# auc_final = roc_auc_score(labels_final, scores_final)
# print(f"ROC AUC (rest vs 4) on best model: {auc_final:.3f}")

# fpr_final, tpr_final, _ = roc_curve(labels_final, scores_final)
# plt.figure()
# plt.plot(fpr_final, tpr_final, label=f'ROC curve (AUC = {auc_final:.3f})')
# plt.plot([0, 1], [0, 1], 'k--')
# plt.xlabel('False Positive Rate')
# plt.ylabel('True Positive Rate')
# plt.title(f'Final ROC Curve (rest vs 4)\nBest Config: bottleneck={best_config[0]}, dropout={best_config[1]}, lr={best_config[2]}, score={best_config[3]}')
# plt.legend()
# plt.show()

# plt.figure()
# plt.hist(err_rest_final, bins=50, alpha=0.5, label='Normal (rest)')
# plt.hist(err_4_final, bins=50, alpha=0.5, label='Held-out Anomaly (4)')
# plt.legend()
# plt.title("Final Reconstruction Error Distribution (rest vs 4)")
# plt.show()