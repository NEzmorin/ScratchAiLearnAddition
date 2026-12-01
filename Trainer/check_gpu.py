"""Fail-fast CUDA verification for Non's."""
from engine import cuda_report
import torch

info=cuda_report()
print("PyTorch:",info["torch"])
print("PyTorch CUDA runtime:",info["cuda"])
print("CUDA available:",info["available"])
if not info["available"]:
    raise SystemExit("CUDA недоступна. Установи CUDA wheel PyTorch; CPU fallback не будет считаться GPU-тестом.")
print("GPU:",info["name"])
print("VRAM total/free:",info["memory_total"],info["memory_free"])
a=torch.randn((2048,2048),device="cuda")
b=torch.randn((2048,2048),device="cuda")
c=a@b
torch.cuda.synchronize()
print("CUDA matrix test: OK",tuple(c.shape),float(c[0,0]))
