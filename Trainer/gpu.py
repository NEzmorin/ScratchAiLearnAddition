"""CUDA discovery, explicit device selection and GPU self-test for Non's Studio."""
from __future__ import annotations

import torch


def cuda_report() -> dict:
    """Return CUDA availability and VRAM information for the desktop UI."""
    available = bool(torch.cuda.is_available())
    info = {
        "available": available,
        "name": "",
        "memory_total": 0,
        "memory_free": 0,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda or ""),
        "device": "CPU",
        "capability": "",
    }
    if available:
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        info.update({
            "name": torch.cuda.get_device_name(index),
            "memory_total": int(total),
            "memory_free": int(free),
            "device": f"cuda:{index}",
            "capability": f"{properties.major}.{properties.minor}",
        })
    return info


def select_device(*, require_cuda: bool = True) -> torch.device:
    """Select CUDA explicitly; refuse silent CPU fallback when requested."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if require_cuda:
        raise RuntimeError(
            "CUDA недоступна. Обучение не запущено на CPU. "
            "Проверь CUDA-сборку PyTorch, драйвер NVIDIA и check_gpu.py."
        )
    return torch.device("cpu")


def configure_cuda(seed: int, device: torch.device) -> None:
    """Apply reproducible seeds and safe CUDA performance settings."""
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except (AttributeError, RuntimeError):
            pass


def cuda_self_test(matrix_size: int = 1024) -> dict:
    """Run and synchronize a real CUDA matrix multiplication; never fakes GPU success."""
    device = select_device(require_cuda=True)
    size = max(128, min(int(matrix_size), 4096))
    a = torch.randn((size, size), device=device)
    b = torch.randn((size, size), device=device)
    result = a @ b
    torch.cuda.synchronize(device)
    if not bool(torch.isfinite(result).all().item()):
        raise RuntimeError("CUDA-тест завершился с нечисловым результатом.")
    return {
        "device": torch.cuda.get_device_name(device),
        "shape": tuple(result.shape),
        "sample": float(result[0, 0].item()),
        "allocated": int(torch.cuda.memory_allocated(device)),
    }
