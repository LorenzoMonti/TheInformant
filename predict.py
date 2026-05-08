import torch
import scipy.io.wavfile as wavfile
import numpy as np
import argparse
from model import TheInformant

def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TheInformant().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    sr, data = wavfile.read(args.in_file)
    x = torch.from_numpy(data.astype(np.float32) / 32768.0).unsqueeze(0).unsqueeze(-1).to(device)

    print("Inference in progress...")
    with torch.no_grad():
        # Process in chunks if file is too large for GPU RAM
        output = model(x)
    
    out_data = output.cpu().numpy().flatten()
    wavfile.write(args.out_file, sr, (out_data * 32768.0).astype(np.int16))
    print(f"Done! Saved to {args.out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_file", type=str, required=True)
    parser.add_argument("--out_file", type=str, default="output.wav")
    parser.add_argument("--model", type=str, required=True)
    predict(parser.parse_args())