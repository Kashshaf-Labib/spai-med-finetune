import torch
import sys
import os

print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

try:
    from spai.models.build import build_model
    from spai.config import get_config
    print("Successfully imported spai modules.")
except ImportError as e:
    print(f"Failed to import spai modules: {e}")
    sys.exit(1)

# Check if weights exist
weights_path = "weights/spai.pth"
if os.path.exists(weights_path):
    print(f"Found weights at {weights_path}")
else:
    print(f"Weights not found at {weights_path}")

print("Environment check passed.")
