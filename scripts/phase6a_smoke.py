"""Isolated single-input deployment checks for the ARM64 components."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def wait_http(process, url, readiness):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Service exited with status {process.returncode}")
        try:
            response = requests.get(url, timeout=3)
            response.raise_for_status()
        except requests.RequestException:
            time.sleep(2)
            continue
        data = response.json()
        if data.get("error"):
            raise RuntimeError(data["error"])
        if readiness(data):
            return data
        time.sleep(2)
    raise TimeoutError(f"Service readiness timeout: {url}")


def planner(source, logs):
    from generation.agent import SceneAugmentAgent
    from generation.llm_client import _RealLLMClient, build_llm_client
    from phase2_smoke import RecordingClient

    client = build_llm_client()
    assert isinstance(client, _RealLLMClient)
    recording = RecordingClient(client, logs, lambda path: requests.get(os.environ["OLLAMA_HOST"] + path, timeout=10).json())
    recording.label = "phase6a"
    decision = SceneAugmentAgent(llm_client=recording, planning_only=True).plan_image(source)
    (logs / "planner.json").write_text(json.dumps(decision, indent=2) + "\n")
    assert len(recording.calls) == 1 and decision["route"] != "router_failed", decision
    resident = requests.get(os.environ["OLLAMA_HOST"] + "/api/ps", timeout=10).json()["models"]
    assert resident and resident[0]["size_vram"] > 0, resident
    return {"core_route": decision["route"], "resident_models": resident}


def verify(source, candidate):
    import torch
    from verification.evaluator import DualTraitEvaluator
    from vismatch import get_matcher

    evaluator = DualTraitEvaluator()
    assert evaluator.device == "cuda"
    matcher = get_matcher(evaluator.matcher_name, device=evaluator.device,
                          max_num_keypoints=evaluator.n_kpts)
    assert type(matcher).__name__ == "SuperpointLightGlue"
    assert type(matcher.extractor).__name__ == "SuperPoint"
    assert type(matcher.matcher).__name__ == "LightGlue"
    for module in (evaluator.model, matcher.extractor, matcher.matcher):
        assert next(module.parameters()).is_cuda
    evaluator.matcher = matcher
    reference = Image.open(source).convert("RGB")
    generated = Image.open(candidate).convert("RGB")
    observed = {}
    handle = matcher.register_forward_hook(lambda _module, _inputs, output: observed.update(output))
    try:
        geometry = evaluator._compute_s_geo(reference, generated)
        diversity = evaluator._compute_s_div(reference, generated)
    finally:
        handle.remove()
    count = len(observed["matched_kpts0"])
    inliers = int(observed["num_inliers"])
    assert count > 0 and inliers > 0 and abs(geometry - inliers / count) < 1e-8
    assert torch.isfinite(evaluator._clip_reference_feature).all()
    return {"matcher": type(matcher).__name__, "matches": count, "inliers": inliers,
            "s_geo": geometry, "s_div": diversity,
            "clip_processor": type(evaluator.processor.image_processor).__name__}


def iclight(source, logs):
    from prompts.rules import build_structured_prompt, ensure_global_iclight_constraints, global_negative_prompt

    base = "http://127.0.0.1:" + os.environ["ICLIGHT_PORT"]
    with (logs / "iclight-adapter.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "-u", str(ROOT / "adapters/iclight_sd15_fc.py")],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            health = wait_http(process, base + "/health",
                               lambda data: data.get("model_loaded") and data.get("generator_ready"))
            assert health["source_commit"] == health["expected_commit"]
            image_path = Path(os.environ["TMPDIR"]) / "iclight-source.jpg"
            with Image.open(source) as image:
                image.convert("RGB").save(image_path, format="JPEG", quality=95)
            prompt = ensure_global_iclight_constraints(build_structured_prompt("global", "overcast", None))
            started = time.monotonic()
            response = requests.post(base + "/generate", json={
                "image_path": str(image_path), "prompt": prompt,
                "negative_prompt": global_negative_prompt(), "seed": 1000,
            }, timeout=300)
            if not response.ok:
                raise RuntimeError(response.text)
            output = Path(response.json()["result_path"])
            with Image.open(output) as image:
                assert image.format == "PNG"
                size = image.size
                image.verify()
            return {"health": health, "output": str(output), "size": size,
                    "seconds": time.monotonic() - started, "prompt": prompt, "seed": 1000}
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    mode, source, candidate, logs = sys.argv[1:]
    logs = Path(logs)
    if mode == "verify":
        result = verify(source, candidate)
    elif mode == "iclight":
        result = iclight(source, logs)
    elif mode == "planner":
        result = planner(source, logs)
    else:
        raise ValueError(f"Unknown smoke mode: {mode}")
    (logs / f"{mode}-result.json").write_text(json.dumps(result, indent=2) + "\n")
