import matplotlib.pyplot as plt
import numpy as np
import scipy.io.wavfile as wavfile
import argparse

def plot_analysis(input_wav, target_wav, pred_wav):
    fs1, x = wavfile.read(input_wav)
    fs2, y_true = wavfile.read(target_wav)
    fs3, y_pred = wavfile.read(pred_wav)

    # Normalize for visual comparison
    y_true = y_true / np.max(np.abs(y_true))
    y_pred = y_pred / np.max(np.abs(y_pred))

    time = np.linspace(0, len(y_true)/fs2, num=len(y_true))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    ax1.plot(time[:2000], y_true[:2000], label="Target (Real Amp)", color="red", alpha=0.7)
    ax1.plot(time[:2000], y_pred[:2000], label="The Informant (Predicted)", color="cyan", linestyle="--")
    ax1.set_title("Waveform Comparison (Zoomed)")
    ax1.legend()

    diff = y_true - y_pred
    ax2.plot(time, diff, label="Residual Error", color="gray", alpha=0.5)
    ax2.set_title("Prediction Error Over Time")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("results_comparison.png")
    print("Plot saved as results_comparison.png")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--pred", required=True)
    args = parser.parse_args()
    plot_analysis(args.input, args.target, args.pred)