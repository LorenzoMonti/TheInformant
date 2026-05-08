# The Informant (GuitarInformer)

**The Informant** is a next-generation neural guitar amplifier profiler. It evolves from the `GuitarLSTM` project by replacing Recurrent Neural Networks with an **Informer-based Transformer** architecture.

## Why The Informant?
- **Attention-Based Tones**: Uses ProbSparse Self-Attention to capture long-term dynamics (sag, sustain, and compression) better than LSTMs.
- **Causal Architecture**: Designed for zero-latency real-time use with Causal Convolutions.
- **Multi-Resolution STFT Loss**: Beyond simple time-domain matching, it optimizes for harmonic frequency accuracy.
- **GuitarML Compatible**: Supports the same dataset formats (WAV DI/Target pairs).

## Installation
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Training
Train the model by providing a clean DI file and the recorded output of a real amplifier:
```bash
python train_informant.py --in_file clean_di.wav --out_file amp_output.wav --name my_amp_model --epochs 50
```

### 2. Prediction (Re-amping)
Apply your trained model to a new guitar track:
```bash
python predict.py --model my_amp_model.pth --in_file new_guitar.wav --out_file processed_guitar.wav
```

### 3. Analysis
Compare the original amp signal with the neural prediction:
```bash
python plot_results.py --input clean_di.wav --target amp_output.wav --pred processed_guitar.wav
```

### 4. Export for Plugins (VST/AU)
Convert the PyTorch model to ONNX for use in real-time environments:
```bash
python export_to_onnx.py --model my_amp_model.pth
```

## Architecture
- **Front-end**: Causal 1D Convolutional Embedding.
- **Core**: Multi-layer Informer Encoder with Causal Attention Masks.
- **Head**: Linear Projection to Sample-space.
- **Loss**: Hybrid ESR + Multi-Resolution Log-Magnitude STFT Loss.

## License
MIT