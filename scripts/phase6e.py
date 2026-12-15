"""Fixed-cohort baseline using the public production CLI and persistent records."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import runpy
import shutil
import sys
import time
from unittest.mock import patch

from PIL import Image, ImageDraw

from phase6b import ROOT, atomic_write_json, main
from phase6d import make_timed_agent
from preprocessing.manifest import build_manifest


def baseline(project, datasets, evidence, output, digest, ollama_api):
    from generation import agent as agent_module

    manifest_path = project / "experiments/phase6e/input-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = manifest["sources"]
    assert len(sources) == 100
    assert set(Counter(item["city"] for item in sources).values()) == {20}
    assert len({(item["city"], item["place_id"]) for item in sources}) == 100

    staging = output / "inputs"
    runtime = output / "production"
    runtime.mkdir()
    for name in ("records", "errors"):
        destination = evidence / name
        destination.mkdir()
        (runtime / name).symlink_to(destination, target_is_directory=True)
    shutil.copyfile(manifest_path, evidence / "input-manifest.json")
    for item in sources:
        source = datasets / item["path"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == item["sha256"]
        link = staging / f"{item['order']:03d}" / item["city"] / item["source_id"]
        link.parent.mkdir(parents=True)
        link.symlink_to(source)

    class BaselineAgent(make_timed_agent()):
        def __init__(self, *args, **kwargs):
            start = time.monotonic()
            super().__init__(*args, **kwargs)
            atomic_write_json(evidence / "verifier-initialization.json", {
                "seconds": time.monotonic() - start, "matcher": type(self.evaluator.matcher).__name__,
            })
            evaluate = self.evaluator.evaluate

            def timed_eval(*args, **kwargs):
                before = time.monotonic()
                result = evaluate(*args, **kwargs)
                self.verification_times.append(time.monotonic() - before)
                return result

            self.evaluator.evaluate = timed_eval
            self.llm_client._client._client.event_hooks["response"].append(self.observe_vlm)

        def observe_vlm(self, response):
            response.read()
            event = {"sample_id": self.sample_id, "stage": self.vlm_stage,
                     "http_status": response.status_code}
            if response.is_success:
                try:
                    choice = response.json()["choices"][0]
                    event["finish_reason"] = choice.get("finish_reason")
                    content = choice["message"]["content"]
                    event["content"] = content
                    if not isinstance(json.loads(content), dict):
                        event["malformed_json"] = True
                except (KeyError, IndexError, TypeError, ValueError):
                    event["malformed_json"] = True
            with (evidence / "vlm-calls.jsonl").open("a") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")

        def plan_image(self, *args, **kwargs):
            self.vlm_stage = "planning"
            try:
                return super().plan_image(*args, **kwargs)
            finally:
                self.vlm_stage = "reflection"

        def run_path(self, *args, **kwargs):
            self.sample_id = kwargs["sample_id"]
            self.verification_times = []
            result = super().run_path(*args, **kwargs)
            assert len(result["reflection_rounds"]) == len(self.verification_times)
            for attempt, seconds in zip(result["reflection_rounds"], self.verification_times):
                attempt["verification_seconds"] = seconds
            result["verification_seconds"] = sum(self.verification_times)
            return result

    command = [str(ROOT / "run.py"), str(staging), "--mode", "plan", "--output", str(runtime),
               "--reflection", "on", "--max-reflections", "3", "--seed", "0"]
    atomic_write_json(evidence / "command.json", {"argv": [sys.executable, *command]})
    with patch.object(sys, "argv", command), patch.object(agent_module, "SceneAugmentAgent", BaselineAgent):
        try:
            runpy.run_path(command[0], run_name="__main__")
        except SystemExit as exc:
            atomic_write_json(evidence / "production-exit.json", {"code": exc.code})

    for name in ("records.jsonl", "summary.json", "experiment.json"):
        if (runtime / name).is_file():
            shutil.copyfile(runtime / name, evidence / name)
    status = ollama_api("/api/ps")
    models = status["models"]
    assert len(models) == 1 and models[0]["digest"] == digest
    assert models[0]["context_length"] == 4096 and models[0]["size_vram"] > 0
    atomic_write_json(evidence / "ollama-resident.json", status)
    summarize(sources, datasets, evidence, output)


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def summarize(sources, dataset, evidence, output):
    from verification.evaluator import DUAL_RAINY_VEHICLE_RELAXED_MIN_DIV, ROUTE_THRESHOLDS

    samples, rounds = [], []
    for item in sources:
        sample_id = item["sample_id"]
        path = evidence / "records" / f"{sample_id}.json"
        record = json.loads(path.read_text()) if path.is_file() else {}
        attempts = record.get("reflection_rounds", [])
        generated = bool(record.get("generated"))
        route, weather, occlusion = [record.get(name) for name in ("route", "weather", "occlusion")]
        first, final = (attempts[0]["eval"], attempts[-1]["eval"]) if generated else ({}, {})
        source = dataset / item["path"]
        if generated:
            assert 1 <= len(attempts) <= (1 if route == "global" else 4)
            assert final["passed"] == record["passed"]
            with Image.open(source) as image:
                size = image.size
            for attempt in attempts:
                scores = attempt["eval"]
                bounds = ROUTE_THRESHOLDS[route]
                div = (DUAL_RAINY_VEHICLE_RELAXED_MIN_DIV
                       if route == "dual" and weather in ("rain", "rainy_night") and occlusion == "vehicle"
                       else bounds["TAU_DIV"])
                accepted = scores["s_geo"] >= bounds["TAU_GEO"] and scores["s_div"] >= div
                assert accepted == scores["passed"] == attempt["acceptance_decision"]["accepted"]
                with Image.open(attempt["image_path"]) as image:
                    assert image.size == size
                    image.verify()
                analysis = attempt.get("vlm_prompt_analysis") or {}
                rounds.append({
                    "sample_id": sample_id, "city": item["city"], "route": route, "weather": weather,
                    "occlusion": occlusion, "round": attempt["round"], "seed": attempt["seed"],
                    "s_geo": scores["s_geo"], "s_div": scores["s_div"], "tau_geo": bounds["TAU_GEO"],
                    "tau_div": div, "accepted": accepted,
                    "generation_seconds": attempt["generation_seconds"],
                    "verification_seconds": attempt["verification_seconds"],
                    "rewrite_parse_error": analysis.get("parse_error"),
                    "prompt_sha256": attempt["prompt_sha256"], "image_path": attempt["image_path"],
                })
        samples.append({
            "sample_id": sample_id, "city": item["city"], "place_id": item["place_id"], "source": str(source),
            "route": route, "weather": weather, "occlusion": occlusion,
            "weather_score": record.get("weather_score"), "occlusion_score": record.get("occlusion_score"),
            "weather_feasibility": record.get("weather_feasibility"),
            "occlusion_feasibility": record.get("occlusion_feasibility"),
            "bad_image": record.get("bad_image"), "skip_reason": record.get("skip_reason"),
            "status": record.get("status", "error" if (evidence / "errors" / f"{sample_id}.json").exists() else "missing"),
            "generated": generated, "initial_s_geo": first.get("s_geo"), "initial_s_div": first.get("s_div"),
            "initial_accepted": first.get("passed"), "final_s_geo": final.get("s_geo"),
            "final_s_div": final.get("s_div"), "final_accepted": final.get("passed"),
            "reflection_rounds": max(len(attempts) - 1, 0), "stop_reason": record.get("stop_reason"),
            "planning_seconds": record.get("planning_seconds"), "generation_seconds": record.get("generation_seconds"),
            "reflection_seconds": record.get("reflection_seconds"),
            "reflection_wall_seconds": record.get("reflection_wall_seconds"),
            "verification_seconds": record.get("verification_seconds"),
            "initial_image": attempts[0]["image_path"] if generated else None,
            "final_image": record.get("output_path") if generated else None,
        })
    csv_file(evidence / "per-sample.csv", samples)
    csv_file(evidence / "per-round.csv", rounds)
    accepted = build_manifest(evidence / "records.jsonl", evidence / "accepted.jsonl")
    generated = [s for s in samples if s["generated"]]
    reflected = [s for s in generated if s["reflection_rounds"] > 0]
    recovered = sum(s["final_accepted"] and not s["initial_accepted"] for s in reflected)
    assert accepted == sum(s["final_accepted"] is True for s in generated)

    def rates(group):
        total = len(group)
        before = sum(row["initial_accepted"] is True for row in group)
        after = sum(row["final_accepted"] is True for row in group)
        return {"generated": total, "initial_accepted": before, "final_accepted": after,
                "initial_rate": before / total if total else None,
                "final_rate": after / total if total else None}

    calls = [json.loads(line) for line in (evidence / "vlm-calls.jsonl").read_text().splitlines()]
    status_counts = dict(Counter(row["status"] for row in samples))
    summary = {
        "requested": len(samples), "status_counts": status_counts, "accepted_yield": accepted / len(samples),
        "overall": rates(generated),
        "per_route": {route: rates([s for s in generated if s["route"] == route]) for route in ROUTE_THRESHOLDS},
        "reflection": {"entered": len(reflected), "recovered": recovered,
                       "recovery_rate": recovered / len(reflected) if reflected else None,
                       "exhausted": sum(not s["final_accepted"] and s["reflection_rounds"] == 3 for s in reflected)},
        "vlm": {stage: {"responses": len(stage_calls), "malformed_json": sum(c.get("malformed_json", False) for c in stage_calls),
                        "length_finish": sum(c.get("finish_reason") == "length" for c in stage_calls),
                        "http_errors": sum(c["http_status"] >= 400 for c in stage_calls)}
                for stage in ("planning", "reflection")
                for stage_calls in [[call for call in calls if call["stage"] == stage]]},
        "server_truncated": len(re.findall(r"truncated = 1\b", (evidence / "ollama.log").read_text())),
        "seconds": {key: sum(float(s[key] or 0) for s in samples)
                    for key in ("planning_seconds", "generation_seconds", "verification_seconds",
                                "reflection_seconds", "reflection_wall_seconds")},
        "initialization": {"lightx2v_ready_seconds": json.loads((evidence / "services.json").read_text())["lightx2v_ready_seconds"],
                           "agent_and_verifier_seconds": json.loads((evidence / "verifier-initialization.json").read_text())["seconds"]},
    }
    atomic_write_json(evidence / "baseline-summary.json", summary)
    scatter(rounds, ROUTE_THRESHOLDS, DUAL_RAINY_VEHICLE_RELAXED_MIN_DIV, evidence / "geometry-diversity.png")
    panels(generated, output)


def scatter(rounds, thresholds, relaxed, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for ax, route in zip(axes, ("global", "local", "dual")):
        ax.axvline(thresholds[route]["TAU_GEO"], color="0.35", linestyle="--")
        ax.axhline(thresholds[route]["TAU_DIV"], color="0.35", linestyle="--")
        if route == "dual":
            ax.axhline(relaxed, color="0.4", linestyle=":", label="Rain + vehicle")
        for accepted, color in [(True, "#19734d"), (False, "#b03e35")]:
            for reflected, marker in [(False, "o"), (True, "^")]:
                points = [r for r in rounds if r["route"] == route and r["accepted"] == accepted
                          and (r["round"] > 1) == reflected]
                if points:
                    ax.scatter([r["s_geo"] for r in points], [r["s_div"] for r in points], alpha=.7,
                               color=color, marker=marker,
                               label=("Accepted" if accepted else "Rejected") + (" reflection" if reflected else " initial"))
        ax.set(title=route.title(), xlabel="Geometry", xlim=(0, 1.02), ylim=(0, None))
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("Diversity")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def panels(samples, output):
    for accepted in (True, False):
        name = "accepted" if accepted else "rejected"
        subset = [s for s in samples if s["final_accepted"] == accepted]
        # Up to two deterministic examples per route, preserving cohort order.
        picked = [sample for route in ("global", "local", "dual")
                  for sample in [s for s in subset if s["route"] == route][:2]]
        canvas = Image.new("RGB", (780, max(1, len(picked)) * 174), "white")
        draw = ImageDraw.Draw(canvas)
        if not picked:
            draw.text((10, 10), f"No {name} candidates", fill="black")
        for i, sample in enumerate(picked):
            for j, (title, path) in enumerate(zip(("Source", "Initial", "Final"),
                                                 (sample["source"], sample["initial_image"], sample["final_image"]))):
                with Image.open(path) as image:
                    preview = image.convert("RGB")
                preview.thumbnail((254, 145), Image.Resampling.LANCZOS)
                x, y = 260 * j, 174 * i
                canvas.paste(preview, (x + (260 - preview.width) // 2, y + 22))
                title = f"{sample['city']} | {sample['route']}" if j == 0 else title
                draw.text((x + 5, y + 4), title, fill="black")
        canvas.save(output / f"{name}-comparison.jpg", quality=90)


def merge_runtime_summary(evidence):
    path = evidence / "baseline-summary.json"
    summary = json.loads(path.read_text())
    summary["resources"] = json.loads((evidence / "resources-summary.json").read_text())
    summary["planner_runtime"] = json.loads((evidence / "ollama-resident.json").read_text())["models"][0]
    with (evidence / "resources.csv").open() as stream:
        start = float(next(csv.DictReader(stream))["unix_seconds"])
    summary["initialization"]["startup_to_verifier_ready_seconds"] = (
        (evidence / "verifier-initialization.json").stat().st_mtime - start
    )
    atomic_write_json(path, summary)


if __name__ == "__main__":
    main(run=baseline, demo=True)
    merge_runtime_summary(Path(sys.argv[3]))
