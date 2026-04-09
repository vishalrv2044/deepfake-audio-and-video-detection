import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import librosa
import numpy as np
from PIL import Image
from tqdm import tqdm
import warnings

# Suppress PyTorch and Librosa warnings for cleaner output
warnings.filterwarnings("ignore")

DATASET_ROOT = "fake-real-audio"
MODEL_SAVE_PATH = "models/custom_deepfake_audio.pt"

# Hyperparameters
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 0.001
IMAGE_SIZE = (224, 224) 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Using device: {device}")

def audio_to_mel_spectrogram(audio_path, target_size=IMAGE_SIZE):
    """
    Converts a .wav file into a Mel-spectrogram image array.
    This effectively turns Audio classification -> Computer Vision!
    """
    # Load audio, ensure consistent sampling rate (16kHz) for uniform mapping
    y, sr = librosa.load(audio_path, sr=16000, duration=3.0) 
    
    # Pad if array is shorter than 3 seconds to guarantee strict image dimensions
    if len(y) < 16000 * 3:
        y = np.pad(y, (0, 16000 * 3 - len(y)), 'constant')
        
    # Generate Mel Spectrogram matrices
    melspec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    melspec_db = librosa.power_to_db(melspec, ref=np.max)
    
    # Normalize mathematically to 0-255 pixels
    melspec_norm = (melspec_db - melspec_db.min()) / (melspec_db.max() - melspec_db.min() + 1e-8)
    melspec_img = (melspec_norm * 255).astype(np.uint8)
    
    # Generate 3-channel RGB for Computer Vision (MobileNetV2 expects 3 channels)
    img = Image.fromarray(melspec_img)
    img = img.resize(target_size, Image.BILINEAR).convert('RGB')
    
    return img

class AudioDeepfakeDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        # Process "Real" class
        real_dir = os.path.join(root_dir, "Real")
        if os.path.exists(real_dir):
            for file in os.listdir(real_dir):
                if file.endswith(".wav"):
                    self.samples.append((os.path.join(real_dir, file), 0)) # 0 = Authentic
                    
        # Process "fake" class
        fake_dir = os.path.join(root_dir, "fake")
        if os.path.exists(fake_dir):
            for file in os.listdir(fake_dir):
                if file.endswith(".wav"):
                    self.samples.append((os.path.join(fake_dir, file), 1)) # 1 = Deepfake
                    
        print(f"[*] Indexed {len(self.samples)} absolute audio clips inside dataset.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        audio_path, label = self.samples[idx]
        
        # Generate the visual representation of sound waves dynamically
        image = audio_to_mel_spectrogram(audio_path)
        if self.transform:
            image = self.transform(image)
            
        return image, label

def train():
    if not os.path.exists(DATASET_ROOT):
        print(f"[!] Error: The dataset directory '{DATASET_ROOT}' is completely missing.")
        return

    # ImageNet standard array normalization
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = AudioDeepfakeDataset(DATASET_ROOT, transform=transform)
    if len(dataset) == 0:
        print("[!] No .wav files detected inside the directory. Aborting...")
        return
        
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # Leverage the proven, ultra-fast Vision CNN framework
    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    os.makedirs("models", exist_ok=True)
    
    print("\n---------------------------------------------------------")
    print("[*] Initiating Custom Deepfake Audio Model Optimization Loop...")
    print("---------------------------------------------------------")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")
        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            progress_bar.set_postfix({'loss': f"{running_loss/total:.4f}", 'accuracy': f"{(correct/total)*100:.2f}%"})
            
    print("\n[*] Optimization Logic Finished!")
    
    # Save structural weights for real-world inference
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"[*] Custom Audio Verification Matrix permanently saved to: => '{MODEL_SAVE_PATH}'\n")

if __name__ == "__main__":
    train()
