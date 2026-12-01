"""Report the selected PyTorch runtime and CUDA device, if available."""
import sys

print(f"Python: {sys.version.split()[0]}")
try:
    import torch
except ImportError:
    raise SystemExit("PyTorch is not installed in this environment. Install it from the official selector.")

print(f"PyTorch: {torch.__version__}")
print(f"CUDA build: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute capability: {torch.cuda.get_device_capability(0)}")
    probe = torch.randn((1024, 1024), device="cuda")
    result = probe @ probe
    torch.cuda.synchronize()
    print(f"GPU tensor test: OK ({result.device})")
else:
    print("The trainer would fall back to CPU. Check that a CUDA-enabled PyTorch wheel is installed.")
