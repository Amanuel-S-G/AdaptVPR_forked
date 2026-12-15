"""Run the original demo wrapper and collect Phase 6D timings and artifacts."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import shutil
import sys
import time
from unittest.mock import patch

from PIL import Image, ImageDraw

from phase6b import ROOT, atomic_write_json, main
from preprocessing.manifest import build_manifest


def make_timed_agent():
    from generation import agent as agent_module
    from generation.llm_client import _RealLLMClient
    from vismatch import get_matcher

    class TimedAgent(agent_module.SceneAugmentAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert isinstance(self.llm_client, _RealLLMClient) and self.reflection_enabled
            matcher = get_matcher("superpoint-lightglue", device=self.evaluator.device,
                                  max_num_keypoints=self.evaluator.n_kpts)
            assert type(matcher).__name__ == "SuperpointLightGlue"
            assert type(matcher.extractor).__name__ == "SuperPoint"
            assert type(matcher.matcher).__name__ == "LightGlue"
            assert all(next(model.parameters()).is_cuda for model in
                       (self.evaluator.model, matcher.extractor, matcher.matcher))
            self.evaluator.matcher = matcher
            reflect = self.reflection_controller.run

            def timed_reflection(**parameters):
                start = time.monotonic()
                result = reflect(**parameters)
                self.reflection_wall_seconds = time.monotonic() - start
                self.reflection_stop_reason = result["stop_reason"]
                return result

            self.reflection_controller.run = timed_reflection

        def _generate(self, *args, **kwargs):
            start = time.monotonic()
            result = super()._generate(*args, **kwargs)
            self.generation_times.append(time.monotonic() - start)
            return result

        def plan_image(self, *args, **kwargs):
            start = time.monotonic()
            decision = super().plan_image(*args, **kwargs)
            self.planning_seconds = time.monotonic() - start
            return decision

        def run_path(self, *args, **kwargs):
            self.generation_times = []
            self.reflection_wall_seconds = 0.0
            self.reflection_stop_reason = None
            self.planning_seconds = 0.0
            result = super().run_path(*args, **kwargs)
            attempts = result["reflection_rounds"]
            assert len(attempts) == len(self.generation_times)
            for attempt, seconds in zip(attempts, self.generation_times):
                attempt["generation_seconds"] = seconds
            result.update(
                planning_seconds=self.planning_seconds,
                generation_seconds=sum(self.generation_times),
                reflection_wall_seconds=self.reflection_wall_seconds,
                reflection_seconds=max(0.0, self.reflection_wall_seconds - sum(self.generation_times[1:])),
                reflection_stop_reason=self.reflection_stop_reason,
            )
            return result

    return TimedAgent


def run_demo(_project, dataset, evidence, output, digest, ollama_api):
    wrapper = ROOT / "tests/run_demo_10.py"
    spec = importlib.util.spec_from_file_location("adaptvpr_original_demo", wrapper)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    sources = demo.load_sources()
    missing = [sample["gsvcities_path"] for sample in sources
               if not (dataset / sample["gsvcities_path"]).is_file()]
    atomic_write_json(evidence / "sources.json", {
        "dataset": str(dataset), "manifest": str(demo.SOURCES_CSV),
        "sources": [{**sample, "sha256": hashlib.sha256((dataset / sample["gsvcities_path"]).read_bytes()).hexdigest()}
                    for sample in sources if sample["gsvcities_path"] not in missing],
        "missing": missing,
    })
    if missing:
        raise FileNotFoundError(f"Exact demo inputs missing: {missing}")

    from generation import agent as agent_module

    TimedAgent = make_timed_agent()
    commands = []
    def execute(command):
        commands.append(command)
        atomic_write_json(evidence / "command.json", {"commands": commands})
        with patch.object(sys, "argv", command[1:]), patch.object(agent_module, "SceneAugmentAgent", TimedAgent):
            runpy.run_path(command[1], run_name="__main__")

    # Run the wrapper's unchanged defaults, forwarding its original CLI arguments.
    wrapper_error = None
    with patch.object(sys, "argv", [str(wrapper), "--gsvcities-root", str(dataset), "--output", str(output)]):
        demo.execute = execute
        try:
            demo.main()
        except (RuntimeError, SystemExit) as exc:
            wrapper_error = f"{type(exc).__name__}: {exc}"

    runtime = output / "qwen4b_reflection_on"
    for filename in ("records.jsonl", "summary.json", "experiment.json"):
        if (runtime / filename).is_file():
            shutil.copyfile(runtime / filename, evidence / filename)
    for dirname in ("records", "errors"):
        if (runtime / dirname).is_dir():
            shutil.copytree(runtime / dirname, evidence / dirname)
    records = demo.load_jsonl(evidence / "records.jsonl")
    status = ollama_api("/api/ps")
    models = status["models"]
    assert len(models) == 1 and models[0]["digest"] == digest
    assert models[0]["context_length"] == 4096 and models[0]["size_vram"] > 0
    atomic_write_json(evidence / "ollama-resident.json", status)
    summarize(records, sources, dataset, evidence, output, wrapper_error)


def summarize(records, sources, dataset, evidence, output, wrapper_error):
    by_id = {record["sample_id"]: record for record in records}
    rows, images = [], []
    for index, sample in enumerate(sources, 1):
        source = dataset / sample["gsvcities_path"]
        record = by_id[Path(sample["source_id"]).stem]
        assert not record["frozen_prompt"]
        attempts = record["reflection_rounds"]
        generated = bool(record["generated"])
        first = attempts[0]["eval"] if generated else {}
        final = attempts[-1]["eval"] if generated else {}
        initial_path = Path(attempts[0]["image_path"]) if generated else None
        final_path = Path(record["output_path"]) if generated else None
        if generated:
            assert 1 <= len(attempts) <= (1 if record["route"] == "global" else 4)
            assert record["passed"] == final["passed"]
            assert record["s_geo"] == final["s_geo"] and record["s_div"] == final["s_div"]
            with Image.open(source) as source_image:
                size = source_image.size
            for path in [Path(attempt["image_path"]) for attempt in attempts] + [final_path]:
                with Image.open(path) as image:
                    assert image.size == size
                    image.verify()
        rows.append({
            "demo": index, "sample_id": record["sample_id"], "source": str(source),
            "route": record["route"], "weather": record.get("weather"), "occlusion": record.get("occlusion"),
            "status": record["status"], "generated": generated,
            "initial_geometry": first.get("s_geo"), "initial_diversity": first.get("s_div"),
            "initial_accepted": first.get("passed"),
            "final_geometry": final.get("s_geo"), "final_diversity": final.get("s_div"),
            "final_accepted": final.get("passed"),
            "reflection_rounds": max(len(attempts) - 1, 0),
            "round_acceptance": json.dumps([a["acceptance_decision"]["accepted"] for a in attempts]),
            "stop_reason": record.get("reflection_stop_reason") or record.get("stop_reason"),
            "planning_seconds": record["planning_seconds"], "generation_seconds": record["generation_seconds"],
            "reflection_seconds": record["reflection_seconds"],
            "reflection_wall_seconds": record["reflection_wall_seconds"],
            "initial_image": initial_path, "final_image": final_path,
        })
        images.append((source, initial_path, final_path))
    with (evidence / "demo-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    def rates(group):
        total = len(group)
        before = sum(row["initial_accepted"] is True for row in group)
        after = sum(row["final_accepted"] is True for row in group)
        return {"generated": total, "initial_accepted": before, "final_accepted": after,
                "initial_rate": before / total if total else None,
                "final_rate": after / total if total else None}

    generated = [row for row in rows if row["generated"]]
    accepted = build_manifest(evidence / "records.jsonl", evidence / "accepted.jsonl")
    assert accepted == sum(row["final_accepted"] is True for row in generated)
    atomic_write_json(evidence / "demo-summary.json", {
        "requested": len(sources), "accepted": accepted, "rejected": len(generated) - accepted,
        "skipped": sum(row["status"] == "skipped" for row in rows),
        "router_failed": sum(row["status"] == "router_failed" for row in rows),
        "overall": rates(generated),
        "per_route": {route: rates([row for row in generated if row["route"] == route])
                      for route in ("global", "local", "dual")},
        "wrapper_error": wrapper_error,
    })
    panel(rows, images, output / "demo-comparison.jpg")


def panel(rows, images, path):
    width, height = 280, 172
    canvas = Image.new("RGB", (3 * width, height * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (row, group) in enumerate(zip(rows, images)):
        condition = " + ".join(value for value in (row["weather"], row["occlusion"]) if value)
        for column, (label, image_path, score) in enumerate(zip(
            ("Source", "Initial", "Final"), group, ("", row["initial_accepted"], row["final_accepted"]),
        )):
            x, y = column * width, index * height
            caption = (f"{row['demo']:02d} {row['route']} {condition}" if column == 0 else
                       f"{label} | {'Accepted' if score else 'Rejected'}" if image_path else f"{label} | {row['status']}")
            draw.text((x + 5, y + 4), caption, fill="black")
            if image_path:
                with Image.open(image_path) as image:
                    preview = image.convert("RGB")
                preview.thumbnail((width - 10, height - 23), Image.Resampling.LANCZOS)
                canvas.paste(preview, (x + (width - preview.width) // 2, y + 20))
    canvas.save(path, quality=90)


if __name__ == "__main__":
    main(run=run_demo, demo=True)
