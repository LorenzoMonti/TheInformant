import torch
from model import TheInformant

def export(pth_path, onnx_path):
    model = TheInformant()
    model.load_state_dict(torch.load(pth_path))
    model.eval()
    
    # Dummy input (1 second of audio at 44.1kHz in mini-batch)
    dummy_input = torch.randn(1, 2048, 1) 
    
    torch.onnx.export(model, dummy_input, onnx_path, 
                      input_names=['input'], 
                      output_names=['output'],
                      dynamic_axes={'input': {1: 'sequence_length'}, 
                                    'output': {1: 'sequence_length'}})
    print(f"Modello esportato in {onnx_path}")

if __name__ == "__main__":
    export("informant_model.pth", "informant_model.onnx")