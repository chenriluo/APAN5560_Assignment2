import torch
import torch.nn.functional as F

def train_model(model, data_loader, criterion, optimizer, device='cpu', epochs=10):
    """
    Train a given PyTorch model.

    Args:
        model: The neural network to train.
        data_loader: DataLoader for training data.
        criterion: Loss function (e.g., nn.CrossEntropyLoss()).
        optimizer: Optimizer (e.g., torch.optim.Adam).
        device: 'cpu' or 'cuda'.
        epochs: Number of training epochs.

    Returns:
        model: The trained model.
    """
    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(data_loader):
            # Move data to device
            inputs, targets = inputs.to(device), targets.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # Backward + optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(data_loader)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}")

    print("Training complete.")
    return model

# ---- New function for Variational Autoencoder ----
def vae_loss_function(recon_x, x, mu, logvar, beta=500):
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return beta * BCE + KLD


def train_vae_model(model, data_loader, optimizer, device='cpu', epochs=10):
    model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        progress_bar = tqdm(data_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for data, _ in progress_bar:
            inputs = data.to(device)
            optimizer.zero_grad()

            recon, mu, logvar = model(inputs)
            loss = vae_loss_function(recon, inputs, mu, logvar)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        print(f"Epoch {epoch+1}/{epochs} - Avg Loss: {running_loss/len(data_loader):.4f}")

    print("Training complete.")
    return model