"""Run two frozen requests against the existing LightX2V adapter."""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request

from PIL import Image


def measure(pid, gpu, log_path, stop):
    with log_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["unix_seconds", "gpu_used_mib", "server_rss_kib", "server_hwm_kib"])
        while not stop.is_set():
            status = Path(f"/proc/{pid}/status")
            try:
                fields = dict(line.split(":", 1) for line in status.read_text().splitlines() if ":" in line)
            except FileNotFoundError:
                return
            try:
                memory = subprocess.check_output(
                    ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=5,
                ).strip()
            except (subprocess.SubprocessError, OSError):
                memory = ""
            writer.writerow([time.time(), memory, *(fields.get(key, "").split()[0] or "" if fields.get(key) else ""
                                                  for key in ("VmRSS", "VmHWM"))])
            stream.flush()
            stop.wait(1)


def main():
    manifest, evidence, output = map(Path, sys.argv[1:])
    records = json.loads(manifest.read_text())
    if [row["route"] for row in records] != ["local", "dual"]:
        raise ValueError("Expected one Local request followed by one Dual request")
    for record in records:
        source = Path(record["source"])
        if hashlib.sha256(source.read_bytes()).hexdigest() != record["source_sha256"]:
            raise ValueError(f"Source hash mismatch: {source}")
        shutil.copyfile(source, output / f"{record['route']}-source.jpg")
    shutil.copyfile(manifest, evidence / "frozen-prompts.json")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    adapter = Path(__file__).resolve().parents[1] / "adapters/lightx2v_qwen_image_edit.py"
    opener = build_opener(ProxyHandler({}))
    stop = threading.Event()
    start = time.monotonic()
    with (evidence / "adapter.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(adapter)], env={**os.environ, "LIGHTX2V_PORT": str(port)},
            stdout=log, stderr=subprocess.STDOUT,
        )
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        monitor = threading.Thread(target=measure, args=(process.pid, gpu, evidence / "resources.csv", stop))
        monitor.start()
        try:
            while time.monotonic() - start < 1800:
                if process.poll() is not None:
                    raise RuntimeError(f"Adapter exited with {process.returncode}")
                try:
                    with opener.open(f"http://127.0.0.1:{port}/health", timeout=3) as reply:
                        health = json.load(reply)
                except (URLError, TimeoutError):
                    time.sleep(2)
                    continue
                if health.get("error"):
                    raise RuntimeError(f"Adapter loading failed: {health['error']}")
                if health.get("model_loaded") and health.get("generator_ready"):
                    break
                time.sleep(2)
            else:
                raise TimeoutError("Adapter did not become ready within 1800 seconds")
            result = {"loading_seconds": time.monotonic() - start, "health": health, "candidates": []}
            result_file = evidence / "results.json"
            result_file.write_text(json.dumps(result, indent=2) + "\n")
            print(f"Adapter ready after {result['loading_seconds']:.2f} seconds", flush=True)
            for record in records:
                route = record["route"]
                source_copy = output / f"{route}-source.jpg"
                with Image.open(source_copy) as image:
                    reference = image.convert("RGB")
                prepared = Path(os.environ["TMPDIR"]) / f"{route}-request.jpg"
                reference.save(prepared, format="JPEG", quality=95)
                payload = {key: record[key] for key in ("prompt", "negative_prompt", "seed")}
                payload.update(image_path=str(prepared), infer_steps=4, guidance_scale=1.0)
                request = Request(f"http://127.0.0.1:{port}/generate",
                                  data=json.dumps(payload).encode(),
                                  headers={"Content-Type": "application/json"})
                begin = time.monotonic()
                try:
                    with opener.open(request, timeout=1800) as reply:
                        raw = Path(json.load(reply)["result_path"])
                except URLError as exc:
                    if hasattr(exc, "read"):
                        print(exc.read().decode(errors="replace"), file=sys.stderr)
                    raise
                elapsed = time.monotonic() - begin
                generated = output / f"{route}-generated.png"
                with Image.open(raw) as image:
                    native_size = image.size
                    candidate = image.convert("RGB")
                if candidate.size != reference.size:
                    candidate = candidate.resize(reference.size, Image.Resampling.LANCZOS)
                candidate.save(generated)
                result["candidates"].append({
                    **record, "seconds": elapsed, "source_copy": str(source_copy),
                    "raw_output": str(raw), "output": str(generated),
                    "native_size": native_size, "paired_size": candidate.size,
                })
                result_file.write_text(json.dumps(result, indent=2) + "\n")
                print(f"{route}: {elapsed:.2f} seconds, {generated}", flush=True)
        finally:
            stop.set()
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            monitor.join(timeout=8)


if __name__ == "__main__":
    main()
