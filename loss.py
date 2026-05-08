import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=[512, 1024, 2048], hop_sizes=[50, 120, 240], win_lengths=[300, 600, 1200]):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def spectral_convergence(self, x_mag, y_mag):
        return torch.norm(y_mag - x_mag, p="fro") / torch.norm(y_mag, p="fro")

    def log_stft_magnitude(self, x_mag, y_mag):
        return F.l1_loss(torch.log(x_mag + 1e-7), torch.log(y_mag + 1e-7))

    def forward(self, x, y):
        x = x.squeeze(-1)
        y = y.squeeze(-1)
        stft_loss = 0
        for f, h, w in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            x_stft = torch.stft(x, f, h, w, torch.hann_window(w).to(x.device), return_complex=True)
            y_stft = torch.stft(y, f, h, w, torch.hann_window(w).to(y.device), return_complex=True)
            x_mag = torch.abs(x_stft)
            y_mag = torch.abs(y_stft)
            stft_loss += self.spectral_convergence(x_mag, y_mag) + self.log_stft_magnitude(x_mag, y_mag)
        return stft_loss / len(self.fft_sizes)

def esr_loss(pred, target):
    # Pre-emphasis filter: y[n] = x[n] - 0.95 * x[n-1]
    p = pred[:, 1:] - 0.95 * pred[:, :-1]
    t = target[:, 1:] - 0.95 * target[:, :-1]
    return torch.sum((t - p)**2) / (torch.sum(t**2) + 1e-10)

def hybrid_loss(pred, target, stft_fn):
    # Balanced loss: Time domain (ESR) + Frequency domain (STFT)
    return esr_loss(pred, target) + 0.5 * stft_fn(pred, target)