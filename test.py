# test_model_only_SANS_EMOJIS.py

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class MedicalAutoencoder(nn.Module):
    def __init__(self):
        super(MedicalAutoencoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def detect_anomaly(model, image_path, threshold, device):
    """Detecter une anomalie"""
    model.eval()
    model.to(device)

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    print(f"[LOAD] Chargement: {image_path}")
    image = Image.open(image_path).convert('L')
    image_tensor = transform(image).unsqueeze(0).to(device)

    print("[ANALYZE] Analyse en cours...")
    with torch.no_grad():
        reconstructed = model(image_tensor)
        error = ((reconstructed - image_tensor) ** 2).mean().item()

    is_anomaly = error > threshold
    confidence = abs(error - threshold) / threshold * 100

    print("\n" + "=" * 70)
    print("RESULTAT DE L'ANALYSE")
    print("=" * 70)
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Erreur: {error:.6f}")
    print(f"Seuil: {threshold:.6f}")

    if is_anomaly:
        print(f"\n[ALERTE] ANOMALIE DETECTEE")
        print(f"Diagnostic: Anomalie potentielle (tumeur/fracture/lesion)")
        print(f"Confiance: {confidence:.1f}%")
    else:
        print(f"\n[OK] IMAGE NORMALE")
        print(f"Diagnostic: Aucune anomalie detectee")
        print(f"Confiance: {confidence:.1f}%")

    print("=" * 70)

    # Visualisation
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Image Originale', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    recon = reconstructed.cpu().squeeze().numpy()
    recon = (recon + 1) / 2
    axes[1].imshow(recon, cmap='gray')
    axes[1].set_title('Reconstruction IA', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    diff = np.abs(image_tensor.cpu().squeeze().numpy() - reconstructed.cpu().squeeze().numpy())
    im = axes[2].imshow(diff, cmap='hot')
    axes[2].set_title('Zones Anormales', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046)

    status = "[ALERTE] ANOMALIE DETECTEE" if is_anomaly else "[OK] NORMAL"
    fig.suptitle(f'{status} - Erreur: {error:.6f} - Seuil: {threshold:.6f}',
                 fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig('result_analysis.png', dpi=150, bbox_inches='tight')
    print(f"\n[SAVE] Visualisation sauvegardee: result_analysis.png\n")
    plt.show()

    return error, is_anomaly


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("DETECTION D'ANOMALIES MEDICALES (TEST SEULEMENT)")
    print("=" * 70)

    print("\n[LOAD] Chargement du modele...")

    try:
        checkpoint = torch.load('medical_model_complete.pth', map_location=device, weights_only=False)
        model = MedicalAutoencoder()
        model.load_state_dict(checkpoint['model_state_dict'])
        threshold = 0.45  # Votre nouveau seuil

        print(f"[OK] Modele charge avec succes!")
        print(f"[INFO] Seuil: {threshold:.6f}")
        print(f"[INFO] Device: {device}\n")

    except FileNotFoundError:
        print("[ERREUR] 'medical_model_complete.pth' introuvable!")
        exit(1)

    image_path = 'img_1.png'

    if not os.path.exists(image_path):
        print(f"[ERREUR] '{image_path}' n'existe pas!")
        print("\nImages disponibles:")

        images = glob.glob('**/*.png', recursive=True) + glob.glob('**/*.jpg', recursive=True)
        if images:
            for img in images[:10]:
                print(f"   - {img}")

        exit(1)

    print(f"[TEST] Analyse de: {os.path.basename(image_path)}\n")
    error, is_anomaly = detect_anomaly(model, image_path, threshold, device)

    print("[OK] Test termine!")
