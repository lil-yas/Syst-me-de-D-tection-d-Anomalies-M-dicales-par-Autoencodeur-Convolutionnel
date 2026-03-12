# medical_anomaly_detection.py
# Système de détection d'anomalies dans les images médicales
# Compatible avec datasets téléchargés (Kaggle, NIH, ISIC, BraTS, etc.)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import glob

# Configuration du device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Device: {device}")


# ============================================================
# MODÈLE: Convolutional Autoencoder
# ============================================================

class MedicalAutoencoder(nn.Module):
    def __init__(self):
        super(MedicalAutoencoder, self).__init__()

        # ENCODER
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

        # DECODER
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
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# ============================================================
# DATASET: Chargement flexible des images
# ============================================================

class FlexibleMedicalDataset(Dataset):
    """
    Dataset flexible pour charger des images médicales depuis:
    - Un dossier avec toutes les images
    - Une structure train/test
    - Plusieurs formats (PNG, JPG, JPEG, DICOM)
    """

    def __init__(self, root_dir, image_size=256, extensions=None):
        self.root_dir = root_dir
        self.image_size = image_size

        # Extensions supportées
        if extensions is None:
            extensions = ['.png', '.jpg', '.jpeg', '.dcm', '.tif', '.bmp']

        # Trouver toutes les images récursivement
        self.image_paths = []
        for ext in extensions:
            self.image_paths.extend(glob.glob(os.path.join(root_dir, '**', f'*{ext}'), recursive=True))

        print(f"✓ {len(self.image_paths)} images trouvées dans {root_dir}")

        # Transformations
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        try:
            # Charger l'image
            if img_path.endswith('.dcm'):
                # Pour les fichiers DICOM (nécessite pydicom)
                try:
                    import pydicom
                    dcm = pydicom.dcmread(img_path)
                    image = Image.fromarray(dcm.pixel_array).convert('L')
                except:
                    # Si pydicom n'est pas installé, essayer comme image normale
                    image = Image.open(img_path).convert('L')
            else:
                image = Image.open(img_path).convert('L')

            # Appliquer les transformations
            image = self.transform(image)

            return image

        except Exception as e:
            print(f"⚠️  Erreur lors du chargement de {img_path}: {e}")
            # Retourner une image vide en cas d'erreur
            return torch.zeros((1, self.image_size, self.image_size))


# ============================================================
# FONCTIONS D'ENTRAÎNEMENT
# ============================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Entraîner pour une epoch"""
    model.train()
    running_loss = 0.0

    for images in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)

        # Forward
        outputs = model(images)
        loss = criterion(outputs, images)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """Valider le modèle"""
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for images in tqdm(dataloader, desc="Validation", leave=False):
            images = images.to(device)
            outputs = model(images)
            loss = criterion(outputs, images)
            running_loss += loss.item()

    return running_loss / len(dataloader)


def train_model(model, train_loader, val_loader, num_epochs, learning_rate, save_path='model.pth'):
    """Entraînement complet"""
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    model.to(device)

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    print(f"\n🚀 Début de l'entraînement")
    print(f"📊 Epochs: {num_epochs} | Batch size: {train_loader.batch_size} | LR: {learning_rate}\n")

    for epoch in range(num_epochs):
        # Entraînement
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # Validation
        val_loss = validate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Sauvegarder le meilleur modèle
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"✓ Meilleur modèle sauvegardé (Val Loss: {val_loss:.4f})")

    # Graphique des pertes
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Courbes d\'apprentissage')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_curves.png')
    print("\n✓ Graphique sauvegardé: training_curves.png")

    return train_losses, val_losses


# ============================================================
# CALCUL DU SEUIL DE DÉTECTION
# ============================================================

def calculate_threshold(model, dataloader, percentile=95):
    """Calculer le seuil de détection basé sur les images normales"""
    model.eval()
    model.to(device)
    errors = []

    print(f"\n📊 Calcul du seuil (percentile {percentile})...")

    with torch.no_grad():
        for images in tqdm(dataloader, desc="Calcul seuil"):
            images = images.to(device)
            outputs = model(images)

            # Erreur de reconstruction par image
            mse = ((outputs - images) ** 2).mean(dim=[1, 2, 3])
            errors.extend(mse.cpu().numpy())

    threshold = np.percentile(errors, percentile)
    print(f"✓ Seuil calculé: {threshold:.6f}")

    # Histogramme des erreurs
    plt.figure(figsize=(10, 5))
    plt.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Seuil (p{percentile})')
    plt.xlabel('Erreur de reconstruction')
    plt.ylabel('Fréquence')
    plt.title('Distribution des erreurs de reconstruction')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('threshold_distribution.png')
    print("✓ Distribution sauvegardée: threshold_distribution.png\n")

    return threshold


# ============================================================
# DÉTECTION D'ANOMALIES
# ============================================================

def detect_anomaly(model, image_path, threshold, save_result=True):
    """Détecter si une image contient une anomalie"""
    model.eval()
    model.to(device)

    # Charger et préparer l'image
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    image = Image.open(image_path).convert('L')
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Reconstruction
    with torch.no_grad():
        reconstructed = model(image_tensor)
        error = ((reconstructed - image_tensor) ** 2).mean().item()

    is_anomaly = error > threshold

    # Visualisation
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Image originale
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Image Originale', fontsize=12)
    axes[0].axis('off')

    # Image reconstruite
    recon_img = reconstructed.cpu().squeeze().numpy()
    recon_img = (recon_img + 1) / 2  # Dénormaliser
    axes[1].imshow(recon_img, cmap='gray')
    axes[1].set_title('Reconstruction', fontsize=12)
    axes[1].axis('off')

    # Carte de différence
    diff = np.abs(image_tensor.cpu().squeeze().numpy() - reconstructed.cpu().squeeze().numpy())
    im = axes[2].imshow(diff, cmap='hot')
    axes[2].set_title('Carte d\'erreur', fontsize=12)
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046)

    # Titre global
    status = "🚨 ANOMALIE DÉTECTÉE" if is_anomaly else "✅ NORMAL"
    color = 'red' if is_anomaly else 'green'
    fig.suptitle(f'{status} | Erreur: {error:.6f} | Seuil: {threshold:.6f}',
                 fontsize=14, fontweight='bold', color=color)

    plt.tight_layout()

    if save_result:
        result_name = os.path.basename(image_path).split('.')[0] + '_result.png'
        plt.savefig(result_name, dpi=150, bbox_inches='tight')
        print(f"✓ Résultat sauvegardé: {result_name}")

    plt.show()

    return error, is_anomaly


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    # ==================== CONFIGURATION ====================
    # 🔧 MODIFIEZ CES CHEMINS SELON VOTRE DATASET
    DATASET_PATH = './archive'  # Chemin vers votre dataset téléchargé
    MODEL_SAVE_PATH = 'medical_autoencoder_best.pth'

    # Hyperparamètres
    IMAGE_SIZE = 256
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    VAL_SPLIT = 0.2  # 20% pour la validation

    print("=" * 60)
    print("🏥 SYSTÈME DE DÉTECTION D'ANOMALIES MÉDICALES")
    print("=" * 60)

    # ==================== CHARGEMENT DES DONNÉES ====================
    print(f"\n📂 Chargement du dataset depuis: {DATASET_PATH}")

    # Créer le dataset complet
    full_dataset = FlexibleMedicalDataset(DATASET_PATH, image_size=IMAGE_SIZE)

    # Diviser en train/validation
    val_size = int(VAL_SPLIT * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    print(f"✓ Dataset divisé: {train_size} images d'entraînement | {val_size} validation")

    # Créer les DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ==================== CRÉATION DU MODÈLE ====================
    model = MedicalAutoencoder()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🧠 Modèle créé: {total_params:,} paramètres")

    # ==================== ENTRAÎNEMENT ====================
    train_losses, val_losses = train_model(
        model, train_loader, val_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        save_path=MODEL_SAVE_PATH
    )

    # ==================== CALCUL DU SEUIL ====================
    # Charger le meilleur modèle
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    threshold = calculate_threshold(model, train_loader, percentile=95)

    # Sauvegarder le seuil
    torch.save({
        'model_state_dict': model.state_dict(),
        'threshold': threshold
    }, 'medical_model_complete.pth')
    print(f"✓ Modèle complet sauvegardé avec seuil: medical_model_complete.pth")

    print("\n" + "=" * 60)
    print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
    print("=" * 60)
    print(f"\n📝 Pour tester sur une nouvelle image:")
    print(f"   detect_anomaly(model, 'chemin/image.png', threshold={threshold:.6f})")


if __name__ == "__main__":
    main()
