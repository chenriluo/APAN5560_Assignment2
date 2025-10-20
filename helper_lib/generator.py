import torch
import matplotlib.pyplot as plt


def generate_samples(model, device, num_samples=10):
    """
    Generate images from random latent vectors using a trained VAE model.
    
    Args:
        model: Trained VAE model (with encoder and decoder).
        device: 'cpu' or 'cuda'.
        num_samples: Number of samples to generate.
    """
    model.to(device)
    model.eval()

    latent_dim = model.encoder.fc_mu.out_features

    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim).to(device)
        samples = model.decoder(z).cpu()

    samples = samples.view(-1, 1, 28, 28)

    fig, axes = plt.subplots(1, num_samples, figsize=(num_samples, 1.5))
    for i in range(num_samples):
        axes[i].imshow(samples[i][0], cmap='gray')
        axes[i].axis('off')

    plt.suptitle("Generated Samples from VAE", fontsize=14)
    plt.show()

