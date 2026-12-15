"""Validate the Phase 5B.2 image on one GH200 without loading checkpoints."""

import platform
import subprocess
import sys
from pathlib import Path

import torch
from packaging.version import Version


def main():
    print(f"Architecture: {platform.machine()}", flush=True)
    print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    assert platform.machine() == "aarch64"
    assert Version(torch.__version__) <= Version("2.8.0")
    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()
    print(torch.cuda.get_device_properties(0), flush=True)

    query = torch.ones((1, 1, 16, 64), device="cuda", dtype=torch.bfloat16)
    result = torch.nn.functional.scaled_dot_product_attention(query, query, query)
    assert result.dtype == torch.bfloat16
    torch.testing.assert_close(result, query)
    print("CUDA BF16 SDPA passed", flush=True)

    import av
    import cv2
    import decord
    import torchaudio
    import torchvision
    from lightx2v import LightX2VPipeline

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from adapters import lightx2v_qwen_image_edit as adapter

    print(f"Native imports: av {av.__version__}, OpenCV {cv2.__version__}, "
          f"Decord {decord.__version__}, TorchAudio {torchaudio.__version__}, "
          f"TorchVision {torchvision.__version__}", flush=True)
    print(f"LightX2V: {adapter._configure_source_checkout()}, {LightX2VPipeline.__module__}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
