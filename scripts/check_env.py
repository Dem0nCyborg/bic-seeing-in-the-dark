"""Environment report (plan Phase 1): versions, GPU, and a tiny snnTorch forward pass.

Usage:  python scripts/check_env.py
Paste the full output into the phase handover.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import env_versions, git_hash, python_ok  # noqa: E402


def main() -> int:
    import torch

    print("=== BIC environment check ===")
    for k, v in env_versions().items():
        print(f"{k:12s} {v}")
    print(f"{'git':12s} {git_hash()}")
    if not python_ok():
        print("WARNING: Python 3.12+ expected (requirements.txt pins need it)")

    print("\n--- devices ---")
    cuda = torch.cuda.is_available()
    print(f"cuda available  {cuda}")
    if cuda:
        print(f"cuda version    {torch.version.cuda}")
        print(f"cudnn version   {torch.backends.cudnn.version()}")
        for i in range(torch.cuda.device_count()):
            print(f"gpu {i}           {torch.cuda.get_device_name(i)}")
    mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    print(f"mps available   {mps}")
    device = torch.device("cuda" if cuda else ("mps" if mps else "cpu"))
    print(f"using device    {device}")

    print("\n--- tiny snnTorch forward pass ---")
    import snntorch as snn
    from snntorch import surrogate

    torch.manual_seed(0)
    T, B = 25, 4
    conv = torch.nn.Conv2d(1, 12, 5).to(device)
    pool = torch.nn.MaxPool2d(2)
    lif = snn.Leaky(beta=0.9, threshold=1.0, spike_grad=surrogate.fast_sigmoid(slope=25),
                    reset_mechanism="subtract", learn_beta=False).to(device)
    x = (torch.rand(T, B, 1, 28, 28, device=device) < 0.3).float()
    mem = lif.reset_mem()
    total = torch.zeros((), device=device)
    t0 = time.perf_counter()
    for t in range(T):
        spk, mem = lif(pool(conv(x[t])), mem)
        total = total + spk.sum()
    loss = total / (T * B)
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000
    grad_ok = conv.weight.grad is not None and torch.isfinite(conv.weight.grad).all().item()
    print(f"output spikes   {int(total.item())} over T={T}, batch={B}, shape per step {tuple(spk.shape)}")
    print(f"backward ok     {grad_ok}  ({dt:.1f} ms)")
    status = grad_ok and total.item() > 0
    print("\nRESULT:", "OK" if status else "FAILED")
    return 0 if status else 1


if __name__ == "__main__":
    raise SystemExit(main())
