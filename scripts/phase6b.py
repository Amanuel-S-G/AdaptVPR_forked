"""Run four production AdaptVPR samples with one resident service set."""

import csv
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import threading
import time

from PIL import Image
import requests

from phase2_smoke import RecordingClient
from phase6a_smoke import wait_http

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generation.batch import atomic_write_json, build_summary, materialize_records, write_record
from preprocessing.manifest import build_manifest
from prompts.rules import build_structured_prompt, ensure_global_iclight_constraints


def free_ports(count):
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]


def sample_memory(path, stop):
    """Sample device memory and total RSS in the pipeline process tree."""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["unix_seconds", "gpu_used_mib", "process_tree_rss_kib"])
        while not stop.is_set():
            memory = subprocess.check_output(
                ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            ).strip()
            rows = subprocess.check_output(["ps", "-eo", "pid=,ppid=,rss="], text=True, timeout=5)
            processes = [tuple(map(int, row.split())) for row in rows.splitlines()]
            pids = {os.getpid()}
            while True:
                descendants = pids | {pid for pid, parent, _ in processes if parent in pids}
                if descendants == pids:
                    break
                pids = descendants
            writer.writerow([time.time(), memory, sum(rss for pid, _, rss in processes if pid in pids)])
            stream.flush()
            stop.wait(1)


def stop_service(name, process, errors):
    if process.poll() is not None:
        errors.append(f"{name} exited before teardown with status {process.returncode}")
        return
    process.terminate()
    try:
        code = process.wait(timeout=20)
        if code not in (0, -15):
            errors.append(f"{name} teardown exit status {code}")
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        errors.append(f"{name} required SIGKILL after 20 seconds")


def frozen_inputs(project, datasets):
    prior = json.loads((project / "experiments/phase5b3/frozen-prompts.json").read_text())
    def image_path(city, frame):
        return datasets / city / "images/test/queries" / frame
    global_source = image_path("bonn", "@00007.0@0@@@@@7@@@@@@@@.jpg")
    global_prompt = ensure_global_iclight_constraints(build_structured_prompt("global", "fog", None))
    entries = [
        {"route": "global", "city": "bonn", "weather": "fog", "occlusion": None,
         "source": str(global_source), "prompt": global_prompt},
        *prior,
    ]
    for entry in entries:
        source = image_path(entry["city"], Path(entry["source"]).name)
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if entry.get("source_sha256", source_hash) != source_hash:
            raise ValueError(f"Frozen source hash differs: {source}")
        entry.update(sample_id="frozen-" + entry["route"], source_id=str(source),
                     source_sha256=source_hash)
    return entries


def main(run=None, *, demo=False):
    project, datasets, evidence, output = map(Path, sys.argv[1:])
    light_port, ic_port, ollama_port = free_ports(3)
    light = f"http://127.0.0.1:{light_port}"
    iclight = f"http://127.0.0.1:{ic_port}"
    ollama = f"http://127.0.0.1:{ollama_port}"
    os.environ.update(
        ADAPTVPR_DISABLE_MOCK="1", ADAPTVPR_FORCE_MOCK_LLM="0", ADAPTVPR_ENABLE_CLOUD_LLM="0",
        ADAPTVPR_VLM_ROUTER_RETRIES="0", ADAPTVPR_PLANNER_API_BASE=ollama + "/v1",
        ADAPTVPR_PLANNER_API_KEY="ollama", ADAPTVPR_PLANNER_MODEL="qwen3-vl:4b-instruct",
        OPENAI_TIMEOUT="180", OPENAI_MAX_RETRIES="0",
        OLLAMA_HOST=ollama, OLLAMA_CONTEXT_LENGTH="4096", OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1",
        OLLAMA_MODELS=str(project / "models/ollama"),
        TORCH_HOME=str(project / "models/torch"), VISMATCH_ROOT=str(project / "external/vismatch"),
        ADAPTVPR_MATCHER_NAME="superpoint-lightglue", ADAPTVPR_CLIP_LOCAL_FILES_ONLY="1",
        ADAPTVPR_CLIP_MODEL_NAME=str(project / "models/clip-vit-base-patch32"),
        ICLIGHT_PORT=str(ic_port), ICLIGHT_AUTO_START="0", ICLIGHT_API_TIMEOUT="300",
        ICLIGHT_API_URL=iclight + "/generate", ICLIGHT_OUTPUT_DIR=str(output / "iclight"),
        ICLIGHT_ROOT=str(project / "external/IC-Light"),
        ICLIGHT_BASE_MODEL_PATH=str(project / "models/stable-diffusion-v1-5"),
        ICLIGHT_MODEL_PATH=str(project / "models/ic-light/iclight_sd15_fc.safetensors"),
        LIGHTX2V_PORT=str(light_port), LIGHTX2V_AUTO_START="0", LIGHTX2V_READY_TIMEOUT="60",
        LIGHTX2V_API_TIMEOUT="300", LIGHTX2V_API_RETRIES="1", LIGHTX2V_CPU_OFFLOAD="1",
        LIGHTX2V_INFER_STEPS="4", LIGHTX2V_GUIDANCE_SCALE="1.0",
        LIGHTX2V_API_URL=light + "/generate", LIGHTX2V_OUTPUT_DIR=str(output / "lightx2v"),
        LIGHTX2V_MODEL_PATH=str(project / "models/Qwen-Image-Edit-2511"),
        LIGHTX2V_LORA_PATH=str(project / "models/Qwen-Image-Edit-2511-Lightning/"
                              "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"),
    )
    sys.path.insert(0, os.environ["VISMATCH_ROOT"])
    manifest_path = (project / "models/ollama/manifests/registry.ollama.ai/library/"
                     "qwen3-vl/4b-instruct")
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert digest == "84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318"
    entries = datasets if demo else frozen_inputs(project, datasets)
    if not demo:
        with (evidence / "frozen-prompts.jsonl").open("w") as stream:
            for entry in entries:
                stream.write(json.dumps(entry) + "\n")

    session = requests.Session()
    session.trust_env = False
    def ollama_api(path):
        response = session.get(ollama + path, timeout=10)
        response.raise_for_status()
        return response.json()

    teardown_errors = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_memory, args=(evidence / "resources.csv", stop))
    sampler.start()
    try:
        with ExitStack() as services:
            def launch(name, argv):
                log = services.enter_context((evidence / (name + ".log")).open("w"))
                process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
                services.callback(stop_service, name, process, teardown_errors)
                return process

            started = time.monotonic()
            light_proc = launch("lightx2v", [sys.executable, "-u", str(ROOT / "adapters/lightx2v_qwen_image_edit.py")])
            # Static LoRA merging took about 15 minutes in Phase 5C.
            deadline = started + 2400
            while time.monotonic() < deadline:
                if light_proc.poll() is not None:
                    raise RuntimeError(f"LightX2V exited during startup: {light_proc.returncode}")
                try:
                    health = session.get(light + "/health", timeout=3).json()
                except requests.RequestException:
                    time.sleep(2)
                    continue
                if health.get("error"):
                    raise RuntimeError(health["error"])
                if health.get("model_loaded") and health.get("generator_ready"):
                    break
                time.sleep(2)
            else:
                raise TimeoutError("LightX2V did not become ready in 2400 seconds")
            light_seconds = time.monotonic() - started
            if run is None or demo:
                ic_proc = launch("iclight", [sys.executable, "-u", str(ROOT / "adapters/iclight_sd15_fc.py")])
            ollama_proc = launch("ollama", [str(project / "external/ollama-0.40.16/bin/ollama"), "serve"])
            ic_health = None
            if run is None or demo:
                ic_health = wait_http(ic_proc, iclight + "/health",
                                      lambda status: status.get("model_loaded") and status.get("generator_ready"))
                assert ic_health["source_commit"] == ic_health["expected_commit"]
            version = wait_http(ollama_proc, ollama + "/api/version", lambda status: bool(status.get("version")))
            assert health["source_commit"] == health["expected_commit"]
            atomic_write_json(evidence / "services.json", {
                "lightx2v": health, "lightx2v_ready_seconds": light_seconds,
                "iclight": ic_health, "ollama": version,
            })
            if run is None:
                run_samples(entries, evidence, output, digest, ollama_api)
            else:
                run(project, entries, evidence, output, digest, ollama_api)
    finally:
        stop.set()
        sampler.join(timeout=12)
        with (evidence / "resources.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        atomic_write_json(evidence / "resources-summary.json", {
            "samples": len(rows),
            "peak_gpu_mib": max((int(row["gpu_used_mib"]) for row in rows), default=None),
            "peak_process_tree_rss_kib": max((int(row["process_tree_rss_kib"]) for row in rows), default=None),
            "teardown_errors": teardown_errors,
        })


def run_samples(entries, evidence, output, digest, ollama_api):
    from generation.agent import SceneAugmentAgent, scheduler_manifest
    from generation.llm_client import _RealLLMClient, build_llm_client
    from verification.evaluator import DUAL_RAINY_VEHICLE_RELAXED_MIN_DIV, ROUTE_THRESHOLDS
    from vismatch import get_matcher

    class TimedAgent(SceneAugmentAgent):
        def _generate(self, *args, **kwargs):
            start = time.monotonic()
            result = super()._generate(*args, **kwargs)
            self.generation_seconds = time.monotonic() - start
            return result

    client = build_llm_client()
    assert isinstance(client, _RealLLMClient)
    recording = RecordingClient(client, evidence, ollama_api)
    recording.label = "phase6b-live"
    random.seed(0)
    agent = TimedAgent(llm_client=recording, reflection_enabled=False, max_generations=1, base_seed=0)
    evaluator = agent.evaluator
    # Populate the production evaluator's matcher via the strict Phase 6A path.
    matcher = get_matcher("superpoint-lightglue", device=evaluator.device,
                          max_num_keypoints=evaluator.n_kpts)
    assert type(matcher).__name__ == "SuperpointLightGlue"
    assert type(matcher.extractor).__name__ == "SuperPoint" and type(matcher.matcher).__name__ == "LightGlue"
    for module in (evaluator.model, matcher.extractor, matcher.matcher):
        assert next(module.parameters()).is_cuda
    evaluator.matcher = matcher
    atomic_write_json(evidence / "experiment.json", {
        "seed": 0, "reflection": False, "mock": False, "sift_fallback": False,
        "matcher": type(matcher).__name__, "thresholds": ROUTE_THRESHOLDS,
        "dual_rainy_vehicle_min_div": DUAL_RAINY_VEHICLE_RELAXED_MIN_DIV,
        "scheduler": scheduler_manifest(), "order": ["live", *[row["sample_id"] for row in entries]],
    })
    live_source = Path(entries[1]["source_id"])
    tasks = [("live", live_source, None), *[
        (entry["sample_id"], Path(entry["source_id"]), entry) for entry in entries
    ]]
    for sample_id, source, entry in tasks:
        agent.generation_seconds = None
        row = agent.run_path(source, output, entry=entry, frozen_prompt=entry is not None, sample_id=sample_id)
        row.update(sample_id=sample_id, run_mode="prompt" if entry else "plan",
                   generation_seconds=agent.generation_seconds)
        write_record(evidence, row)
        assert row["status"] != "router_failed", row
        if entry is None:
            assert len(recording.calls) == 1 and not row["frozen_prompt"]
            status = ollama_api("/api/ps")
            atomic_write_json(evidence / "ollama-resident.json", status)
            models = status["models"]
            assert len(models) == 1 and models[0]["digest"] == digest
            assert models[0]["context_length"] == 4096 and models[0]["size_vram"] > 0
        else:
            assert row["generated"] and row["route"] == entry["route"] and row["final_prompt"] == entry["prompt"]
        if row["generated"]:
            assert row["rounds_used"] == 1 and not row["reflection_enabled"]
            thresholds = ROUTE_THRESHOLDS[row["route"]]
            tau_div = thresholds["TAU_DIV"]
            if row["route"] == "dual" and row.get("weather") in {"rain", "rainy_night"} and row.get("occlusion") == "vehicle":
                tau_div = DUAL_RAINY_VEHICLE_RELAXED_MIN_DIV
            assert 0 <= row["s_geo"] <= 1 and 0 <= row["s_div"] <= 1
            assert row["passed"] == (row["s_geo"] >= thresholds["TAU_GEO"] and row["s_div"] >= tau_div)
            assert row["eligible_for_training"] == row["passed"]
            path = Path(row["output_path"])
            assert ("rejected" in path.relative_to(output).parts) == (not row["passed"])
            with Image.open(source) as original, Image.open(path) as result:
                assert result.size == original.size
                result.verify()
        print(sample_id, row["route"], row["status"], row["generation_seconds"], flush=True)
    records = materialize_records(evidence, [task[0] for task in tasks])
    count = build_manifest(evidence / "records.jsonl", evidence / "accepted.jsonl")
    accepted = [json.loads(line) for line in (evidence / "accepted.jsonl").read_text().splitlines()]
    assert count == len(accepted) == sum(row["passed"] for row in records)
    assert {row["output_path"] for row in accepted} == {row["output_path"] for row in records if row["passed"]}
    atomic_write_json(evidence / "summary.json", build_summary(records, requested=len(tasks)))


if __name__ == "__main__":
    main()
