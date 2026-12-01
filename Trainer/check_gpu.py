"""Fail-fast CUDA verification for Non's Studio."""
from gpu import cuda_report, cuda_self_test

if __name__ == "__main__":
    info = cuda_report()
    print("PyTorch:", info["torch"])
    print("PyTorch CUDA runtime:", info["cuda"] or "not available")
    print("CUDA available:", info["available"])
    if not info["available"]:
        raise SystemExit("CUDA недоступна: обучение на CPU не будет считаться GPU-тестом.")
    print("GPU:", info["name"])
    print("VRAM total/free:", info["memory_total"], info["memory_free"])
    print("CUDA matrix test:", cuda_self_test())
