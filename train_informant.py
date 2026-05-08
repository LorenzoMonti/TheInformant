import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import scipy.io.wavfile as wavfile
import numpy as np
import argparse
import os

# Import model and losses from dedicated files
from model import TheInformant
from loss import MultiResolutionSTFTLoss, hybrid_loss

class AudioDataset(Dataset):
    def __init__(self, input_wav, target_wav, seq_len=2048):
        # Load audio files
        sr_in, in_data = wavfile.read(input_wav)
        sr_out, out_data = wavfile.read(target_wav)
        
        # Float32 normalization (compatible with GuitarML)
        self.in_data = in_data.astype(np.float32) / 32768.0
        self.target_data = out_data.astype(np.float32) / 32768.0
        self.seq_len = seq_len

        # Ensure files have the same length
        min_len = min(len(self.in_data), len(self.target_data))
        self.in_data = self.in_data[:min_len]
        self.target_data = self.target_data[:min_len]

    def __len__(self):
        return (len(self.in_data) // self.seq_len) - 1

    def __getitem__(self, idx):
        # Take non-overlapping segments for efficiency
        start = idx * self.seq_len
        end = start + self.seq_len
        x = self.in_data[start:end].reshape(-1, 1)
        y = self.target_data[start:end].reshape(-1, 1)
        return torch.from_numpy(x), torch.from_numpy(y)

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Dataset and DataLoader initialization
    dataset = AudioDataset(args.in_file, args.out_file, seq_len=args.seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Modello
    model = TheInformant(d_model=64, n_heads=4, n_layers=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Initialize the STFT Loss
    stft_criterion = MultiResolutionSTFTLoss().to(device)

    print(f"--- Starting Training: {args.name} ---")
    print(f"Device: {device} | Epochs: {args.epochs} | Seq Len: {args.seq_len}")

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            pred = model(x)
            
            # Hybrid Loss calculation (ESR + STFT)
            # Loss receives signals and STFT function as parameter
            loss = hybrid_loss(pred, y, stft_criterion)
            
            # Backpropagation
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{args.epochs}] -> Loss: {avg_loss:.6f}")

    # Final saving
    if not os.path.exists('models'):
        os.makedirs('models')
    
    save_path = f"models/{args.name}.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved at: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train The Informant - Neural Amp Profiler")
    parser.add_argument("--in_file", type=str, required=True, help="Path to clean DI wav")
    parser.add_argument("--out_file", type=str, required=True, help="Path to target amp wav")
    parser.add_argument("--name", type=str, default="informant_model")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=0.0005)
    
    args = parser.parse_args()
    train(args)