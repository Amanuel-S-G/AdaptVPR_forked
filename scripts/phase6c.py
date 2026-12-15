"""Resume the production reflection controller from real rejected rounds."""

import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import time

from PIL import Image, ImageDraw

from phase6b import main
from generation.batch import atomic_write_json
from prompts.rules import build_structured_prompt


def hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def jpeg_hash(image):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return hash_bytes(buffer.getvalue())


def panel(case, source, rounds, output):
    width, height = 300, 235
    canvas = Image.new("RGB", (width * (len(rounds) + 1), height), "white")
    draw = ImageDraw.Draw(canvas)
    tiles = [(source, f"{case} | source")] + [
        (Path(row["image_path"]), f"R{row['round']}  {'accepted' if row['accepted'] else 'rejected'}"
         f"  G={row['s_geo']:.3f} D={row['s_div']:.3f}")
        for row in rounds
    ]
    for index, (path, title) in enumerate(tiles):
        with Image.open(path) as image:
            preview = image.convert("RGB")
            preview.thumbnail((width - 10, height - 33), Image.Resampling.LANCZOS)
        canvas.paste(preview, (width * index + (width - preview.width) // 2, 24))
        draw.text((width * index + 7, 7), title, fill="black")
    canvas.save(output)


def run(project, entries, evidence, output, digest, ollama_api):
    from generation.agent import SceneAugmentAgent
    from generation.llm_client import _RealLLMClient, build_llm_client
    from generation.reflection_controller import ReflectionController, _image_b64
    from verification.evaluator import DUAL_RAINY_VEHICLE_RELAXED_MIN_DIV, ROUTE_THRESHOLDS
    from vismatch import get_matcher

    real = build_llm_client()
    assert isinstance(real, _RealLLMClient)

    class ObservedController(ReflectionController):
        def _observe_rewrite(self, method, source, failed, prompt, feedback, decision, index):
            expected_images[:] = [_image_b64(source), _image_b64(failed)]
            try:
                return method(source, failed, prompt, feedback, decision, index)
            finally:
                expected_images.clear()

        def _local_rewrite(self, *args):
            return self._observe_rewrite(super()._local_rewrite, *args)

        def _dual_rewrite(self, *args):
            return self._observe_rewrite(super()._dual_rewrite, *args)

    expected_images, calls, wire, generation = [], [], [], []

    def observe_planner(response):
        if not expected_images:
            return
        body = json.loads(response.request.content)
        urls = [part["image_url"]["url"] for part in body["messages"][-1]["content"]
                if part["type"] == "image_url"]
        assert urls == ["data:image/jpeg;base64," + item for item in expected_images]
        wire.append({"status": response.status_code,
                     "ordered_image_sha256": [hash_bytes(url.encode()) for url in urls]})

    real._client._client.event_hooks["response"].append(observe_planner)

    class ObservedClient:
        def chat_with_images(self, **kwargs):
            images = kwargs["images"]
            rewrite = bool(expected_images)
            if rewrite:
                assert images == expected_images and len(images) == 2
            start = time.monotonic()
            try:
                raw = real.chat_with_images(**kwargs)
                error = None
                return raw
            except Exception as exc:
                raw, error = None, str(exc)
                raise
            finally:
                calls.append({"rewrite": rewrite, "seconds": time.monotonic() - start,
                              "image_count": len(images), "system": kwargs["system"],
                              "raw": raw, "error": error})

    agent = SceneAugmentAgent(llm_client=real, reflection_enabled=True, max_generations=4)
    evaluator = agent.evaluator
    matcher = get_matcher("superpoint-lightglue", device=evaluator.device,
                          max_num_keypoints=evaluator.n_kpts)
    assert type(matcher).__name__ == "SuperpointLightGlue"
    assert type(matcher.extractor).__name__ == "SuperPoint" and type(matcher.matcher).__name__ == "LightGlue"
    assert all(next(module.parameters()).is_cuda for module in (evaluator.model, matcher.extractor, matcher.matcher))
    evaluator.matcher = matcher
    previous = project / "experiments/phase6b/6764362"
    cases = []
    for case in ("live", "frozen-local"):
        decision = json.loads((previous / "records" / f"{case}.json").read_text())
        initial = decision["reflection_rounds"][0]
        assert decision["route"] == "local" and not initial["eval"]["passed"]
        cases.append((case, decision, initial,
                      json.loads((previous / "000-call.json").read_text())["latency_seconds"] if case == "live" else 0,
                      decision["generation_seconds"]))

    # Search a fixed, small list of ordinary Dual prompts for one numerical rejection.
    searches = []
    for index, (entry, weather) in enumerate(((entries[2], "overcast"), (entries[1], "overcast"),
                                             (entries[2], "fog")), 1):
        decision = dict(entry, route="dual", weather=weather, occlusion="vehicle")
        prompt = build_structured_prompt("dual", weather, "vehicle", decision["position"])
        source = Image.open(decision["source_id"]).convert("RGB")
        decision["source_path"] = decision["source_id"]
        seed = 433226887 + index
        start = time.monotonic()
        candidate = agent._generate_with_seed(source, prompt, "dual", decision, seed)
        seconds = time.monotonic() - start
        result = agent._eval_to_dict(evaluator.evaluate(source, candidate, entry=decision))
        path = output / f"dual-screen-{index}.jpg"
        candidate.save(path, quality=95)
        initial = dict(round=1, prompt=prompt, seed=seed, eval=result, image_path=str(path))
        searches.append({**initial, "source_path": decision["source_path"], "weather": weather, "seconds": seconds})
        atomic_write_json(evidence / "dual-screen.json", {"candidates": searches})
        if not result["passed"]:
            cases.append(("dual", decision, initial, 0, seconds))
            break
    assert len(cases) == 3, "No rejected Dual candidate in the three-case screen"

    rows = []
    for case, decision, initial, planning_seconds, initial_seconds in cases:
        directory = output / case
        directory.mkdir()
        source_path = Path(decision["source_path"])
        with Image.open(source_path) as image:
            source = image.convert("RGB")
        initial_path = directory / "round-1.jpg"
        shutil.copyfile(initial["image_path"], initial_path)
        with Image.open(initial_path) as image:
            rejected = image.convert("RGB")
        assert source.size == rejected.size
        original_prompt = initial["prompt"]
        source_jpeg = jpeg_hash(source)
        calls.clear()
        wire.clear()
        generation.clear()

        def observe_generator(response, *args, **kwargs):
            if response.request.method != "POST":
                return
            body = json.loads(response.request.body)
            actual = hash_bytes(Path(body["image_path"]).read_bytes())
            assert actual == source_jpeg
            generation[-1].update(source_jpeg_sha256=actual, http_status=response.status_code)
            assert body["seed"] == generation[-1]["seed"]

        def generate(image, prompt, route, entry, seed):
            assert image is source
            generation.append({"seed": seed})
            start = time.monotonic()
            candidate = agent._generate_with_seed(image, prompt, route, entry, seed)
            generation[-1]["seconds"] = time.monotonic() - start
            return candidate

        hooks = agent.lightx2v._session.hooks["response"]
        hooks.append(observe_generator)
        controller = ObservedController(llm_client=ObservedClient(), llm_model=agent.reflection_controller.llm_model,
                                        evaluator=evaluator, generate=generate)
        try:
            result = controller.run(source=source, initial_candidate=rejected, initial_prompt=original_prompt,
                                    initial_eval=initial["eval"], decision=decision, output_dir=directory,
                                    base_seed=initial["seed"])
        finally:
            hooks.remove(observe_generator)
            atomic_write_json(evidence / f"{case}-trace.json", {"vlm_calls": calls, "rewrite_http": wire,
                                                               "generation": generation})
        attempts = result["attempts"]
        assert len(attempts) == len(wire) == len(generation)
        assert all(item["status"] == 200 and len(item["ordered_image_sha256"]) == 2 for item in wire)
        assert all(item["http_status"] == 200 and item["source_jpeg_sha256"] == source_jpeg for item in generation)
        assert 1 <= len(attempts) <= 3
        assert all(not attempt["acceptance_decision"]["accepted"] for attempt in attempts[:-1])
        assert result["passed"] == attempts[-1]["acceptance_decision"]["accepted"]
        assert result["stop_reason"] == ("passed_dual_trait_verifier" if result["passed"]
                                         else "max_reflections_without_dual_trait_pass")
        assert result["passed"] or len(attempts) == 3

        case_rows = []
        groups = []
        for call in calls:
            if call["rewrite"]:
                groups.append([])
            groups[-1].append(call)
        for index, attempt in enumerate([{**initial, "image_path": str(initial_path)}, *attempts]):
            scores = attempt["eval"]
            bounds = ROUTE_THRESHOLDS[decision["route"]]
            div_min = bounds["TAU_DIV"]
            if decision["route"] == "dual" and decision.get("weather") in {"rain", "rainy_night"} and decision["occlusion"] == "vehicle":
                div_min = DUAL_RAINY_VEHICLE_RELAXED_MIN_DIV
            accepted = scores["s_geo"] >= bounds["TAU_GEO"] and scores["s_div"] >= div_min
            assert accepted == scores["passed"]
            if index:
                assert accepted == attempt["acceptance_decision"]["accepted"]
            analysis = attempt.get("vlm_prompt_analysis") or {}
            case_rows.append({
                "case": case, "route": decision["route"], "round": attempt["round"],
                "source_path": str(source_path), "image_path": attempt["image_path"],
                "initial_prompt": original_prompt, "refined_prompt": attempt["prompt"] if index else "",
                "seed": attempt["seed"], "s_geo": scores["s_geo"], "s_div": scores["s_div"],
                "diagnosis": json.dumps(analysis.get("concrete_visible_failures", []), ensure_ascii=False),
                "corrective_instructions": analysis.get("rewritten_reflection_prompt", ""),
                "accepted": accepted, "planning_seconds": planning_seconds if not index else 0,
                "reflection_seconds": sum(call["seconds"] for call in groups[index - 1]) if index else 0,
                "generation_seconds": generation[index - 1]["seconds"] if index else initial_seconds,
                "stop_reason": result["stop_reason"] if index == len(attempts) else "",
            })
        atomic_write_json(evidence / f"{case}-rounds.json",
                          {"initial": initial, "attempts": attempts, "stop_reason": result["stop_reason"]})
        panel(case, source_path, case_rows, directory / "comparison.png")
        rows.extend(case_rows)
        with (evidence / "rounds.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(case, result["stop_reason"], len(attempts), flush=True)

    status = ollama_api("/api/ps")
    assert len(status["models"]) == 1
    model = status["models"][0]
    assert model["digest"] == digest and model["context_length"] == 4096 and model["size_vram"] > 0
    atomic_write_json(evidence / "ollama-resident.json", status)


if __name__ == "__main__":
    main(run=run)
