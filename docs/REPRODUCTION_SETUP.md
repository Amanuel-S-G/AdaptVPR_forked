# AdaptVPR reproduction setup

Validated 2026-12-11. This is a local core-environment baseline, not a claim to
reproduce the authors' complete software stack or real-model results.

## Repository and storage

- Branch: `reproduction`.
- Baseline commit: `b5d31e822ea3a99dbe885f0d388cfaf1f83141b5`.
- Origin: `https://github.com/Amanuel-S-G/AdaptVPR_forked.git`.
- Upstream: `https://github.com/chenshunpeng/AdaptVPR.git`.
- Current project parent: `/mnt/data/projects/codebase/environment_aware_vpr`.
- Repository: `<project>/AdaptVPR_forked`.
- Environment: `<project>/environments/adaptvpr-repro`.
- Third-party repositories, weights and data: `<project>/external`, `models`,
  `datasets`; these remain empty in Phase 1.
- Evidence: `<project>/experiments/phase1-2026-12-11`; final mock outputs are in
  `mock-isolated/`. Earlier `initial-shell-*` evidence predates the isolation fix.

Source `configs/reproduction.env.sh` in Bash to configure only the current shell.
It derives paths from the repository location; set `ADAPTVPR_PROJECT_ROOT` first
to override the parent. It sets Conda, pip, Hugging Face, Torch, CUDA, XDG and
temporary caches under `<project>/cache`, disables user-site packages and bytecode
writes, and clears inherited `PYTHONPATH`/`PYTHONHOME`. No `.condarc`, shell startup
file or Ollama configuration was changed. Normal Conda prefix registration may
update Conda's environment registry.

Existing resources were inspected, not moved or modified:

- Conda 22.11.1 at `/home/amanuel/miniconda_4.9.2`; environments `anyloc`,
  `dml_cpu`, `dml_cuda`, `learn-feat-repr`, `learn-feat-repr-gpu`, `myvprbenchenv`,
  `sue_env`. No `adaptvpr-repro` or cached Python 3.10 runtime existed.
- Existing root caches: Hugging Face ~604 MiB, Torch ~1.5 GiB, pip ~25 GiB,
  Conda packages ~29 GiB. HF contained a LAION CLIP variant and Nordland metadata,
  not the reference `openai/clip-vit-base-patch32` snapshot.
- `/mnt/data/Datasets` (~513 GiB) and `/mnt/data/ollama-models` (~22 GiB) are
  reusable shared stores. Phase 1 needed neither, so no copies were made.
- Thirteen existing CUDA wheel archives are exposed by untracked symlinks in
  `<project>/cache/reused-wheels` (about 2.03 GB of shared archives). These links
  depend on the existing shared pip cache and are not portable artifacts.

Final new storage: environment ~5.4 GiB, project cache ~1.2 GiB excluding symlink
targets, experiment evidence ~3 MiB. About 329 GiB remained on `/mnt/data`;
root remained at 89% use with about 73 GiB available.

## Validated dependency versions

| Component | Version |
| --- | --- |
| Python / pip | 3.10.22 / 26.2.2 |
| PyTorch / CUDA runtime / cuDNN package | 2.6.0+cu124 / 12.4 / 9.1.0.70 |
| Transformers / tokenizers / HF Hub | 4.57.6 / 0.22.2 / 0.36.2 |
| NumPy / Pillow | 1.26.4 / 11.3.0 |
| OpenAI / python-dotenv | 1.109.1 / 1.2.1 |
| requests / tqdm / Pydantic | 2.32.5 / 4.67.1 / 2.12.5 |

All 56 installed distributions, including transitive dependencies and packaging
tools, are pinned in
[`configs/reproduction-linux-x86_64-py310.constraints.txt`](../configs/reproduction-linux-x86_64-py310.constraints.txt).
The upstream `requirements.txt` is unchanged. NumPy 1.x and Transformers 4.x were
selected to keep this baseline conservative. The PyTorch CUDA 12.4 wheel is an
[official supported distribution](https://pytorch.org/get-started/previous-versions/#v260);
the driver's reported CUDA 13.2 does not require a matching runtime wheel.

No torchvision, torchaudio, Diffusers, FastAPI, Uvicorn, VisMatch, IC-Light or
LightX2V stack was installed. `safetensors` is required transitively by Transformers;
the adapter requirements file was not installed. No model checkpoints or datasets
were downloaded. Existing Conda environments and Ollama were not modified.

## Reproduce or activate

Run from the repository root in Bash. Existing installations only need the first
three commands and `conda activate adaptvpr-repro`; do not recreate the prefix.

```bash
source configs/reproduction.env.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
test "$(git branch --show-current)" = reproduction

# Only for a new environment:
conda create --prefix "$ADAPTVPR_REPRO_ENV" --override-channels -c defaults \
  python=3.10.22 pip=26.2.2 -y
conda activate adaptvpr-repro
constraints=configs/reproduction-linux-x86_64-py310.constraints.txt

# Optional local reuse: run only when the 13 validated symlinks are present.
# This explicit offline step prevents pip preferring index copies over find-links.
if [ -d "$ADAPTVPR_PROJECT_ROOT/cache/reused-wheels" ]; then
  python -m pip install --no-index --no-deps -c "$constraints" \
    "$ADAPTVPR_PROJECT_ROOT"/cache/reused-wheels/nvidia*.whl
fi

python -m pip install -c "$constraints" torch==2.6.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -c "$constraints" -r requirements.txt
python -m pip install -c "$constraints" pip setuptools wheel packaging
python -m pip check
```

For byte-for-byte package selection, the local evidence also includes
`conda-explicit-linux-64.txt`, `pip-freeze.txt`, and pip install reports with wheel
URLs/hashes. The constraints pin versions, not artifact hashes. The CUDA wheel
selection and Conda explicit spec are Linux x86-64 specific: resolve an ARM64
environment separately on Arrhenius rather than copying this prefix or wheel set.

## Validation and repeatable tests

Run after activation; these commands perform no real-model inference:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pip check
python - <<'PY'
import sys, torch, openai, dotenv, PIL, requests, tqdm, numpy, pydantic
from transformers import CLIPModel, CLIPProcessor
assert sys.version_info[:2] == (3, 10)
assert torch.cuda.is_available()
print(sys.executable, torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())
x = torch.ones((256, 256), device='cuda')
assert torch.all(x @ x == 256).item()
torch.cuda.synchronize()
PY
python -m unittest discover -s tests -p 'test_*.py' -v
# Choose a NEW directory for every smoke run; existing evidence is not overwritten.
python scripts/phase1_smoke.py \
  --output "$ADAPTVPR_PROJECT_ROOT/experiments/phase1-repeat"
```

Observed final results:

- Real imports succeeded for every root requirement, `CLIPModel`, `CLIPProcessor`,
  agent, evaluator and manifest modules. OpenAI client construction succeeded
  without making a request. Separate imports avoid the unit suite's NumPy stubs.
- `pip check`: `No broken requirements found.` The pinned requirements also passed
  an offline pip dry-run with no changes needed.
- GPU: RTX 4090 Laptop; driver 595.112.07; compute capability 8.9; CUDA available;
  actual CUDA matrix multiplication passed. NVML reported 16,376 MiB total and
  15,774 MiB free before validation; Torch reported 15,946/15,528 MiB total/free
  after context initialization. These are point-in-time measurements from different APIs.
- All **16 existing unit tests passed**, including temporary-image/JSON tests.
- Mock planning: three generated records covering Global/Local/Dual; two accepted,
  one rejected; the Local candidate exercised all three reflections.
- Mock frozen prompts: twelve generated records; six accepted and six rejected;
  all initial prompts unchanged. Resume preserved all twelve record/image hashes.
- Validated JSON/JSONL agreement, experiment metadata, image dimensions, intermediate
  paths, accepted/rejected separation, prompt hashes and eligibility flags.
- Manifest exports contained exactly two and six mock training candidates,
  respectively, and excluded every rejected candidate. **Do not use these mock
  manifests or pass rates as training data or scientific results.**
- Git ignore probes passed for `.env`, environments, external code, models,
  datasets, caches, experiments, `.venv` and outputs. Actual resource directories
  are siblings of the Git repository and therefore outside its tracking scope.

Evidence files: `environment-validation.json`, `unit-tests.log`, `pip-check.log`,
`mock-pipeline.log`, `mock-isolated/validation.json`, `conda-transaction.json`,
`torch-install.json`, `core-install.json`, `reused-wheels.json`,
`cache-deduplication.json`, and `git-hygiene.json`.

## Problems encountered and limits

1. The session's original working directory no longer existed after relocation.
   All work used the new repository explicitly; sandbox approval was needed for
   writes there and GPU access. GPU validation outside the sandbox succeeded.
2. The inherited `PYTHONPATH` included ROS Python 3.12 packages. The project helper
   now clears it; validation and the full suite were repeated in isolation. Those
   system packages were not installed into the new environment or included in pins.
3. Pip preferred index downloads despite `--find-links`; the attempted reuse did
   not avoid those initial CUDA downloads. A retained 664,752,741-byte duplicate
   cuDNN cache body was SHA-256 checked and replaced by a link to the unchanged
   shared cache. The explicit offline step above avoids this on future setups.
4. Conda 22's redirected `--json` stream contained progress/control bytes. The raw
   log was retained and the successful final transaction saved as clean JSON.
5. Phase 1 has no remaining execution blocker. Real planner/generator/matcher
   inference, official demo data, model acceptance quality and ARM64 deployment
   remain unvalidated and belong to later phases. No generation, routing,
   prompting, verification or acceptance methodology was changed. Nothing was
   committed or pushed.

## Phase 2: real Qwen vision planner through Ollama

Validated 2026-12-11 on `reproduction`, baseline
`94a63abea1753f3110dbb8b782d4f8c991bf42fd` (the committed Phase 1 setup).
Integration is **configuration-only**: production client, planner, scheduler,
prompt rules, reflection contracts and verification thresholds are unchanged.
The only new tracked-source candidate is `scripts/phase2_smoke.py`, plus this
updated document. `.env` is local and Git-ignored. No commit/push was made.

### Server, configuration and model identity

- Existing Ollama **0.40.16**, active system service, user `ollama`, executable
  `/usr/local/bin/ollama serve`; native API and `/v1/chat/completions` work.
- Existing service configuration already sets
  `OLLAMA_MODELS=/mnt/data/ollama-models`. This shared store was reused, not moved.
  Setting `OLLAMA_MODELS` only in a client shell would not relocate the service's
  downloads. No service/configuration or existing model was modified.
- Downloaded **`qwen3-vl:4b-instruct`**, GGUF, **4.0B / Q4_K_M**, `llamacpp` runner;
  installed manifest size **3,337,225,651 bytes** (~3.11 GiB).
  Digest: `84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318`.
- Existing `qwen3:8b` and `qwen3.8:latest` digests were unchanged. No other model
  was unloaded or removed. Qwen's bundled vision encoder is included; no separate
  AdaptVPR verifier CLIP weights, VisMatch, IC-Light or LightX2V were installed.
- All **56 dependency versions still match the Phase 1 constraints**. No packages
  or Conda environments were changed. Python 3.10.22, OpenAI 1.109.1 and
  PyTorch 2.6.0+cu124 remain the baseline; Ollama executes the planner independently
  of this Python environment's PyTorch runtime.

The local `.env`, based on `configs/default.env.example`, contains:

```dotenv
ADAPTVPR_PLANNER_API_BASE=http://127.0.0.1:11434/v1
ADAPTVPR_PLANNER_API_KEY=ollama
ADAPTVPR_PLANNER_MODEL=qwen3-vl:4b-instruct
OPENAI_TIMEOUT=120
OPENAI_MAX_RETRIES=0
ADAPTVPR_ENABLE_CLOUD_LLM=0
ADAPTVPR_FORCE_MOCK_LLM=0
ADAPTVPR_DISABLE_MOCK=1
ADAPTVPR_VLM_ROUTER_RETRIES=0
```

All routing and prompt settings remain at their template values, including
weather eligibility **0.55** and occlusion eligibility **0.58**. The harness
injects the verified real client and temporarily enables mock generators and
mock evaluation only inside its mixed-backend stage, restoring strict mode
in `finally`. It never uses the global mock-LLM switch.

### Repeat the validation

From the repository in Bash, reuse the existing environment; do not reinstall:

```bash
source configs/reproduction.env.sh
python_bin="$ADAPTVPR_REPRO_ENV/bin/python"
test "$(git branch --show-current)" = reproduction
# Already downloaded here. On a new machine, inspect the SERVER's model storage
# before downloading; this command leaves existing models intact.
# ollama pull qwen3-vl:4b-instruct

"$python_bin" scripts/phase2_smoke.py \
  --inputs "$ADAPTVPR_PROJECT_ROOT/experiments/phase2-planner/inputs.json" \
  --output "$ADAPTVPR_PROJECT_ROOT/experiments/phase2-planner/run-repeat" \
  --repeat-index 1 --repeat 2 --mixed-count 4
"$python_bin" -m unittest discover -s tests -p 'test_*.py' -v
"$python_bin" -m pip check
```

Use a **new output directory** on every run. The input manifest is a JSON list
such as `[{"id":"street","path":"/existing/image.jpg"}, ...]`; relative image
paths resolve beside the manifest. Choose a valid `--repeat-index` (use 0 for
one image). The local eight-image manifest references existing shared datasets,
not copied data: three Bonn query PNGs, three Freiburg query JPEGs, and matching
summer/winter Nordland frames. Nordland is an out-of-domain railway control,
not a substitute for the official street-view demo. Source hashes and encoded
JPEG previews are retained. Nothing from GSV-Cities was downloaded.

The harness returns **exit 1 for any strict schema mismatch**, even when the
production planner successfully normalizes the response. Both observed runs
returned 1 for this reason; neither had API errors or a failed pipeline assertion.
This signal is intentional and should not be mistaken for an all-green quality
validation. Raw responses are never repaired by the harness. It uses existing
private capability/reflection methods for controlled diagnostics, so future
upstream interface changes may require updating this script.

### Results and resource measurements

Evidence root: `<project>/experiments/phase2-planner/`.
`run-01` preserves initial cold-start evidence; `run-02` uses the final harness,
adds identical-text/different-image controls, repeats a usable street image,
omits defect hints from reflection feedback, and exercises Dual mock generation.

| Measurement | Initial run | Final run |
| --- | --- | --- |
| Real VLM requests / valid JSON objects | 15 / 15 | 18 / 18 |
| Strict field/type/enum compliance | 11/15 | 17/18 |
| API errors / timeouts | 0 / 0 | 0 / 0 |
| First request, model initially not resident | 45.51 s | 4.75 s |
| Median warm planning request | 3.00 s | 2.93 s |
| Warm planning range | 1.81–3.53 s | 2.65–3.37 s |
| Peak sampled total GPU memory | 4,798 MiB | 4,798 MiB |
| Peak sampled system memory used | 19,104 MiB | 19,246 MiB |

The second first request is a reload after Ollama's residency expired, with disk
and runtime caches already warm; it is not equivalent to the first-ever load.
Latency includes SDK transport and generation, excluding post-request diagnostics.
Warm statistics cover planning/repeated planning, not reflection/mixed requests.
Resources were polled approximately every 0.5 s plus query overhead: these are
**observed system-wide peaks**, not exact model allocations. Final baseline was
172 MiB GPU and 15,169 MiB system memory used; final observed increases were
4,626 MiB GPU and ~4,077 MiB system memory. Other processes can affect these deltas.
`ollama ps` reported **100% GPU**, **4096-token active context**, ~3.6 GB loaded
model size. The model metadata's 262144 context limit is not the active context.
All responses ended with `finish_reason=stop`; no truncation was observed.

Eight serial `plan_image()` decisions were identical across runs:

| Input | Weather / occlusion scores | Route / condition |
| --- | --- | --- |
| Bonn close facade | 0.0 / 0.0 | Skip; bad image |
| Bonn open road | 0.8 / 0.8 | Global / overcast |
| Bonn narrow street with parked cars | 0.8 / 0.8 | Local / vehicle |
| Freiburg open street | 0.8 / 0.8 | Dual / overcast + vehicle |
| Freiburg traffic queue | 0.8 / 0.8 | Global / overcast |
| Freiburg street with vegetation | 0.8 / 0.8 | Local / vehicle |
| Nordland summer and winter railway | 0.0 / 0.0 each | Skip; bad image |

Placement text varied with the image, e.g. `center of road, near white lane
markings`, `parking bay`, and `right lane, behind white car, near crosswalk`.
Final prompts use the existing deterministic rules: Global starts `overcast
street scene, uniform cloudy sky, soft diffuse daylight`; Local asks for the
existing controlled multi-occlusion policy; Dual combines heavy overcast and
one large vehicle. Full prompts, scene attributes, quota scores and normalized
records are in `results.json`. Route diversity is partly scheduler state, not
proof of varied VLM scoring. Planning-only runs do not update accepted-Global
weather counts; they do not simulate the full generation/acceptance trajectory.

The controlled test held filename/city text fixed (`controlled.jpg`/`controlled`):
facade scores were 0.0/0.0 with `bad_image=true`; the open street scored 0.8/0.6
with `bad_image=false`. This supports actual image dependence. Repeating the
same usable image three times with identical metadata preserved scores 0.8/0.8,
weather `overcast`, occluder `vehicle`, and safe-weather list; wording varied.
Changing metadata in the controlled test also changed its occlusion score, so
these observations are not evidence of deterministic or calibrated scoring.

Both two-image reflection calls used a **synthetic diagnostic black rectangle**
on a real source, plus fabricated failure feedback. In the final run the feedback
did not name the defect. Local and Dual identified the black artifact and absent
vehicle; Dual also identified missing rain. They returned valid corrective
prompt JSON in 3.39 s / 2.75 s. These test prompt rewriting, not a real verifier
or successful repair. Local also hallucinated a side-border violation (the mask
has 25% side clearance), and Dual's `occluder_change` field said `none` despite
its rewritten prompt requesting a van. Existing authoritative contracts remain
appended and unchanged. Reflection quality therefore needs further evaluation.

Final mixed test: one Skip, **Global mock rejection**, **Local mock acceptance**,
and **Dual mock rejection**, using a real Qwen planning call for each. Output
existence/dimensions and training-eligibility flags were checked. Evidence is
explicitly under `mixed-MOCK-NOT-TRAINING`; mock scores and even accepted mock
images **must not be treated as training data or scientific acceptance results**.
The initial run also covered a Global mock acceptance and Local mock rejection.

### Compatibility, limitations and evidence

- Existing OpenAI client works unchanged: text plus RGB JPEG data URLs, longest
  side <=1024, JPEG quality 90; `response_format={"type":"json_object"}`;
  temperature 0.2; normal message `content`. Encoded files are validated and
  retained beside each call. No thinking/reasoning content or `<think>` wrapper
  appeared; this instruct model advertises vision/completion/tools, not thinking.
  Results do not establish compatibility of other Qwen/thinking tags.
- JSON-object mode enforces syntax, **not the requested schema or semantic quality**.
  Initial responses sometimes returned `safe_global_weathers: null`; one skipped
  railway response in each run used literal `"null"` weather/occlusion strings.
  The existing normalization handled these observed cases, so no client fix or
  production regression test was needed. Final strict compliance was 94.4%, not
  100%. Schema-only checks also miss copied prompt placeholders in skipped scenes.
- All five usable street scenes received 0.8/0.8 and only `overcast` in the safe
  list, including already-overcast Bonn images and a crowded Freiburg street.
  Broad scene discrimination works; placement legality, score calibration,
  weather diversity and reflection precision remain quality risks. No prompt,
  sampling, schema-enforcement or threshold change was made to hide them.
- `plan_image()` uses the parent directory name as city (`images` for Bonn and
  Freiburg); source provenance in the manifest supplies the actual collection.
  This behavior was preserved. Cross-image filename controls are recorded
  separately from normal production planning.
- All **16 existing unit tests passed** again; `pip check` passed. No dependency
  installation was performed. All 56 installed versions match the constraint
  file; pip's Conda build has a local direct-URL entry in `pip freeze`, so version
  comparison uses installed distribution metadata rather than that URL.
- Evidence: `inspection-before.json`, `tags-after-pull.json`, `model-pull.jsonl`,
  `inputs.json`, `contact-sheet.jpg`, both run logs, and per-run `metadata.json`,
  `calls/*-http-response.json` (SDK response bodies), `calls/*-call.json` (raw text,
  parsed JSON, schema diagnostics, latency, request text and Ollama residency),
  encoded JPEG inputs, `resources.jsonl`, `results.json`, `summary.json`.
  `unit-tests.log`, `pip-check.log`, `pip-freeze.txt`, and `final-checks.json`
  capture tests, package consistency, model preservation, disk and Git hygiene.

There is no transport or laptop-capacity blocker for this planner. Strict schema
reliability and semantic quality remain open findings. Real generation,
verification, full reflection repair, the official ten-image demo and Arrhenius
ARM64 execution remain unvalidated and require later phases.

## Phase 3: independent real verification

Validated 2026-12-11 on `reproduction`, baseline
`c23309d791e339131b924f7abfee53f2cabd14a9`. Production Python code, score formulas,
thresholds, planner, scheduler and prompts are unchanged. No commits or pushes.
Evidence: `<project>/experiments/phase3-verification/run-01` (15 pairs, exit 0).

### Dependencies and model provenance

The latest inspected VisMatch commit (`f931d505675658e7511ea36d79e1e492f456dc61`)
requires Python >=3.11 and Kornia >=0.9.2. Instead, the existing Python 3.10
baseline uses **VisMatch v1.5.0**, commit
`91f6f967821fc150750ef1601d37bc9c17645393`, in `<project>/external/vismatch`.
Only its LightGlue submodule was initialized, at
`eb42fee2d71449efb0aa5c10549752b5d75384d8`.

This is a **source installation through `VISMATCH_ROOT`**, matching AdaptVPR's
local-import interface; it is not a full pip installation of all VisMatch
backends. The upstream aggregate requirements include many unrelated matchers.
Only the SuperPoint–LightGlue runtime and plotting dependencies were installed;
other VisMatch backends are not promised to work. Neither external checkout was
patched. VisMatch itself is therefore absent from `pip list`; its Git commit is
recorded separately. No compatibility fix or new production regression test was
needed. Real identity/ratio/repeated-score assertions live in the smoke script.

All **56 existing core distributions retained their exact versions**. Fifteen
additions are pinned in
[`configs/reproduction-phase3-linux-x86_64-py310.constraints.txt`](../configs/reproduction-phase3-linux-x86_64-py310.constraints.txt):

- Runtime: torchvision **0.21.0+cu124** (matching torch 2.6.0+cu124),
  opencv-python **4.11.0.86**, Kornia **0.8.2**, kornia_rs **0.2.0**,
  SciPy **1.15.3**, yacs **0.1.8**.
- Plots/transitive dependencies: matplotlib **3.10.7**, contourpy **1.3.2**,
  cycler **0.12.1**, fonttools **4.65.0**, kiwisolver **1.5.1**,
  pyparsing **3.3.3**, python-dateutil **3.0.0**, six **1.17.0**, tzdata **2026.6**.

OpenCV 4.11 keeps compatibility with the pinned NumPy 1.26.4; newer OpenCV builds
may require NumPy 2. Kornia 0.8.2 satisfies this VisMatch revision's <0.8.3 bound.
The pinned CUDA torchvision wheel avoids a torch/torchvision binary mismatch.
No adapter, IC-Light or LightX2V dependencies were installed.

Model identities and SHA-256 hashes are in the portable
[`configs/reproduction-phase3-models.json`](../configs/reproduction-phase3-models.json)
lock; local paths and download evidence are in `models.json` under the evidence root.

| Model | Exact identity | Weight bytes |
| --- | --- | ---: |
| CLIP | `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, `pytorch_model.bin` | 605,247,071 |
| SuperPoint | cvg/LightGlue release `v0.1_arxiv`, `superpoint_v1.pth` | 5,206,086 |
| LightGlue | same release, `superpoint_lightglue.pth`; cache filename `superpoint_lightglue_v0-1_arxiv.pth` | 47,500,279 |

Combined weight storage is **657,953,436 bytes (~627.5 MiB)**, plus small
configuration/tokenizer files. CLIP lives in the project HF cache, with
`<project>/models/clip-vit-base-patch32` a symlink to its exact snapshot;
matcher weights live in `<project>/cache/torch/hub/checkpoints`. No duplicate
model copies were created. Inspected shared caches contained LAION CLIP but no
matching OpenAI CLIP/SuperPoint/LightGlue weights, so these were downloaded.
VisMatch's small HF metadata repository was cached separately at revision
`9e107aab029f416f0683a70f5ef27d806a6a960f`; it is not a second matcher checkpoint.

Existing external licences still apply: VisMatch is BSD-3-Clause, LightGlue is
Apache-2.0, and the SuperPoint source includes its separate Magic Leap notice.
The OpenAI CLIP repository/model documentation applies to CLIP. AdaptVPR's licence
does not replace those terms; files remain in their original external locations.

Local `.env` now uses portable, repository-relative paths:

```dotenv
VISMATCH_ROOT=../external/vismatch
ADAPTVPR_CLIP_MODEL_NAME=../models/clip-vit-base-patch32
ADAPTVPR_CLIP_LOCAL_FILES_ONLY=1
ADAPTVPR_MATCHER_NAME=superpoint-lightglue
```

### Exact computation and configuration

The smoke script calls the **existing evaluator methods**, with no synthetic
scores. It initializes `vismatch.get_matcher("superpoint-lightglue", device=device,
max_num_keypoints=2048)` directly and injects that instance into the evaluator.
This uses the production loader's arguments while avoiding its SIFT fallback
branch. It verifies wrapper/extractor/matcher classes as `SuperpointLightGlue`,
`SuperPoint`, and `LightGlue`. Missing weights, unexpected source revisions,
tracked external edits, class mismatches and inference errors fail validation.

- Appearance: Transformers `CLIPModel` + original **slow `CLIPImageProcessor`**,
  resize/center crop to 224, 512-dimensional image projection, float32 normalized
  embeddings. `s_div = clip(1 - cosine_similarity, 0, 1)`. The existing
  single-reference cache remains active. CLIP loads with `local_files_only=True`.
- Geometry: source/candidate are re-encoded as RGB JPEG quality **95**, then
  VisMatch resizes each to **512 x 512** (including aspect-ratio distortion).
  Its SuperPoint extraction internally resizes to **1024**, then maps keypoints
  back to the 512 coordinate frame. These upstream defaults were preserved.
- SuperPoint: max 2048 keypoints, descriptor dimension 256, NMS radius 4,
  detection threshold 0.0005, border removal 4.
- LightGlue: 9 layers, 4 heads, filter threshold 0.1, `depth_confidence=-1`,
  `width_confidence=-1` (no early stopping/pruning), `flash=True`, `mp=False`.
  No separate FlashAttention package was installed; PyTorch SDPA is available.
- Geometry estimation: OpenCV **homography**, `USAC_MAGSAC`, reprojection threshold
  **3 pixels** in the 512 coordinate frame, max iterations **2000**, confidence
  **0.995**. `s_geo = clip(num_inliers / tentative_matches, 0, 1)`; zero matches
  yields zero. This is not a fundamental-matrix estimator or a coverage score.
- CLIP, SuperPoint and LightGlue parameters were on **cuda:0**. OpenCV homography
  estimation, JPEG encoding and file operations are CPU work.

All existing route policies were exercised through `evaluate()` with real
inference, including the exception; both inequalities are inclusive:

| Policy | Minimum geometry | Minimum diversity |
| --- | ---: | ---: |
| Global | 0.78 | 0.15 |
| Local | 0.82 | 0.09 |
| Dual | 0.72 | 0.20 |
| Dual with rain/rainy_night + vehicle | 0.72 | 0.12 |

The rain+vehicle entry is a **counterfactual policy probe**, not a claim that the
candidate contains rain or a vehicle. No new criteria were introduced.

### Controlled results and limitations

Fifteen pairs used existing Bonn/Freiburg street images and one aligned Nordland
location across summer/fall/spring/winter. The natural seasonal pairs use matching
location filenames, not pixel registration. Viewpoint/condition pairs use the
local datasets' zero-based ground truth and sorted filenames; pair IDs and GT
indices are in `pairs.json`. Original dataset files were never written.

Artificial diagnostics are recorded explicitly: brightness x1.5, contrast x1.7,
gamma 2.8 with RGB scales (0.55,0.65,0.9), white fog blend alpha 0.65, and dark
rectangles covering approximately 15% / 45% of image area. These are test inputs,
not real weather, realistic occluders, or generator outputs.

| Pair | Inliers / matches | Geometry | Diversity | Passing score policies |
| --- | ---: | ---: | ---: | --- |
| Identical street | 1985/1985 | 1.0000 | 0.0000 | None |
| Brightness | 1748/1748 | 1.0000 | 0.0289 | None |
| Contrast | 1570/1571 | 0.9994 | 0.0408 | None |
| Strong artificial illumination | 1401/1401 | 1.0000 | 0.2294 | All |
| Artificial fog | 1588/1588 | 1.0000 | 0.1191 | Local |
| Partial artificial occlusion | 1511/1511 | 1.0000 | 0.1728 | Global, Local, Dual rain+vehicle |
| Large artificial occlusion | 995/998 | 0.9970 | 0.5304 | All |
| Summer–fall | 212/386 | 0.5492 | 0.0378 | None |
| Summer–spring | 334/485 | 0.6887 | 0.0518 | None |
| Summer–winter | 170/282 | 0.6028 | 0.1222 | None |
| Bonn viewpoint/day–evening | 303/597 | 0.5075 | 0.1741 | None |
| Freiburg viewpoint/lighting | 30/134 | 0.2239 | 0.1671 | None |
| Different cities | 9/43 | 0.2093 | 0.3087 | None |
| Railway versus street | 10/18 | 0.5556 | 0.4646 | None |

A second identical control (railway) also returned 1.0/0.0, with 2040/2040
inliers. All 15 pairs completed without errors. Repeating real inference for the
four policy entries preserved each pair's scores within 1e-6.

Observed limitations, without changing the method:

1. **Large invalid masks can pass both metrics.** The mask removes many features,
   but the remaining 995/998 correspondences still agree; the denominator does
   not penalize lost coverage. CLIP sees a large change and the policy has only a
   minimum diversity threshold. This does not establish a valid training sample.
2. **Scores do not identify the intended edit.** Fog passes the Local numeric
   policy even though Local forbids weather changes. Prompt semantics and
   reflection gates are outside this independent two-score test.
3. **Same place is not the same viewpoint.** All sampled natural seasonal and
   cross-traversal pairs failed geometry. Visual inspection confirms alignment,
   viewpoint, lighting, occlusion and non-planar scene differences; a single
   homography need not fit these. These are robustness diagnostics, not proof
   of erroneous rejection under a fixed-viewpoint augmentation policy.
4. **Inlier ratios need their counts for interpretation.** The unrelated railway/
   street pair scored 0.556 from only 18 tentative matches. It was rejected, but
   the ratio alone exaggerates the strength of the evidence. No minimum-match
   rule was added.
5. The sample is deliberately small; no calibration, dataset-level acceptance
   rate, or improvement to the original methodology is claimed.

### Performance, tests and artifacts

With models already on local disk, CLIP initialization took **1.12 s** and matcher
initialization **0.145 s**; the first combined verification took **0.340 s**.
An earlier first CLIP load took 2.90 s. These exclude download time and vary with
OS caches. Sixty warmed route evaluations had median **76.9 ms/pair**, range
**67.7–146.1 ms**, including geometry, appearance and policy. They reuse the
existing reference-feature cache; this is serial warm throughput, not a cold
batch benchmark. Diagnostic hooks copy match coordinates and previews to CPU,
so timings include that observation overhead; plotting is outside timed calls.

Peak observed system-wide GPU usage was **1696 MiB**, versus 172 MiB baseline.
PyTorch peak allocated/reserved memory was **1174/1228 MiB** during paired tests.
Peak system RAM used (`MemTotal - MemAvailable`) was **15019 MiB**, versus
13684 MiB baseline. Sampling interval was ~0.5 s plus query overhead, so these
are observed peaks, not exact maxima or model-only memory. Ollama `/api/ps` was
empty before testing; no Ollama model needed unloading, and none was removed.

All **16 existing unit tests passed**, and **`pip check` passed**. All 56 core pins
and 15 additional pins match installed metadata. No compatibility patch was
needed. The initial local probe emitted a harmless VisMatch metadata-cache
warning; caching the tiny HF metadata repo's `main` reference resolved it before
the full run. Transformers emitted its existing slow-processor notice, and
Matplotlib clipped two previews' ~1e-7 floating overshoot for display only.
Neither affected scoring or required a source edit.

Artifacts under the evidence root:

- `run-01/results.csv` and `results.jsonl`: scores, keypoints, tentative matches,
  inliers, actual matcher, each policy's geometry/diversity/pass flags and timings.
- `run-01/geometry-appearance.{png,svg,pdf}`: three route threshold panels,
  including the relaxed Dual line; labels correspond to CSV row numbers.
- `run-01/pairs-{01,06,11}.jpg`: source/candidate panels; `correspondences/*.png`:
  all 15 pairs, with green inliers/red outliers and at most 100 displayed matches.
  Visualization subsampling does not change score computation.
- `run-01/match-arrays/*.npz`: all keypoints, matches, inliers and homographies;
  `diagnostic-inputs/*.png`: artificial inputs; `metadata.json`, `summary.json`,
  `resources.jsonl`: configuration, timings and resource evidence.
- Dependency resolution/install reports, `models.json`, source/input manifests,
  `unit-tests.log`, `pip-check.log`, `packages.json` and `final-checks.json`.

### Repeat the validation or provision the selected backend

Run from the repository root in Bash. Existing installations need only the
helper and smoke commands; installation commands below are for a new machine.
The existing helper keeps all caches and temporary JPEGs under the project.

```bash
source configs/reproduction.env.sh
python_bin="$ADAPTVPR_REPRO_ENV/bin/python"
test "$(git branch --show-current)" = reproduction
core=configs/reproduction-linux-x86_64-py310.constraints.txt
extra=configs/reproduction-phase3-linux-x86_64-py310.constraints.txt

# New installation only:
# git clone https://github.com/gmberton/vismatch.git "$ADAPTVPR_PROJECT_ROOT/external/vismatch"
# git -C "$ADAPTVPR_PROJECT_ROOT/external/vismatch" checkout 91f6f967821fc150750ef1601d37bc9c17645393
# git -C "$ADAPTVPR_PROJECT_ROOT/external/vismatch" submodule update --init vismatch/third_party/LightGlue
# "$python_bin" -m pip install -c "$core" torchvision==0.21.0+cu124 --no-deps \
#   --index-url https://download.pytorch.org/whl/cu124
# "$python_bin" -m pip install -c "$core" -r "$extra"

# Ollama must have no resident model; `ollama stop MODEL` unloads memory only.
ollama ps
"$python_bin" scripts/phase3_smoke.py \
  --pairs "$ADAPTVPR_PROJECT_ROOT/experiments/phase3-verification/pairs.json" \
  --models-manifest configs/reproduction-phase3-models.json \
  --output "$ADAPTVPR_PROJECT_ROOT/experiments/phase3-verification/run-repeat"
"$python_bin" -m unittest discover -s tests -p 'test_*.py' -v
"$python_bin" -m pip check
```

For checkpoint provisioning on a new machine, run this once after the helper;
it uses the tracked model lock and standard caches, and does not download datasets:

```bash
"$python_bin" - <<'PY'
import json, os
from pathlib import Path
from huggingface_hub import snapshot_download
import torch
lock = json.loads(Path('configs/reproduction-phase3-models.json').read_text())
c = lock['clip']
snapshot = snapshot_download(c['id'], revision=c['revision'],
                             allow_patterns=[f['name'] for f in c['files']])
alias = Path(os.environ['ADAPTVPR_PROJECT_ROOT']) / 'models/clip-vit-base-patch32'
if not alias.exists():
    alias.symlink_to(snapshot, target_is_directory=True)
for weight in lock['matcher_weights']:
    torch.hub.load_state_dict_from_url(weight['url'], file_name=weight['path'],
                                      map_location='cpu', weights_only=True)
# Metadata-only upstream access; optional for computation, avoids offline warning.
snapshot_download('vismatch/superpoint-lightglue', allow_patterns=['README.md', '.gitattributes'])
PY
```

Supply your own pair manifest if the shared datasets are unavailable. Each row
needs `id`, `reference`, `kind`, and either `candidate` or `transform`; paths may
be relative to the manifest. Copy the existing manifest's transform schema for
diagnostics. Use a new output directory each time. Model/source hashes are
checked before inference, and both HF and Transformers are set offline during
validation. The smoke script reuses the Phase 2 resource monitor.

There is no remaining blocker for independent laptop verification. Full
real-generation integration, reflection repair and ARM64/HPC deployment remain
unvalidated. The selected x86-64 wheels are not an Arrhenius environment lock.

## Phase 4: real IC-Light Global generation

Validated 2026-12-11 on `reproduction`, baseline
`170b5e8bdf727840e3905da79a662494093551e8`. Evidence root:
`<project>/experiments/phase4-iclight`; the complete run is `run-01` (exit 0).
All inference is real. No production adapter, planner, scheduler, prompt rule,
score formula or threshold was changed. No commits or pushes were made.

### Isolated environment and reference assets

Created `<project>/environments/adaptvpr-iclight`, Python **3.10.22**. All **71**
packages in `adaptvpr-repro` still match their Phase 1/3 pins. The new environment
contains 58 distributions, exactly pinned in
[`configs/reproduction-phase4-iclight-linux-x86_64-py310.constraints.txt`](../configs/reproduction-phase4-iclight-linux-x86_64-py310.constraints.txt).
Key versions:

| Component | Version |
| --- | --- |
| torch / CUDA runtime | 2.6.0+cu124 / 12.4 |
| diffusers / transformers | 0.32.2 / 4.57.6 |
| accelerate / huggingface_hub | 1.2.1 / 0.36.2 |
| FastAPI / Starlette / Uvicorn | 0.115.12 / 0.46.2 / 0.34.2 |
| Pydantic / safetensors | 2.12.5 / 0.8.0 |
| NumPy / Pillow | 1.26.4 / 11.3.0 |

The adapter, rather than the upstream Gradio demo, determined the runtime.
`adapters/requirements.txt` alone is incomplete for real inference: torch,
Diffusers, Transformers and their runtime dependencies are also needed.
The upstream demo pins Diffusers 0.27.2 and Transformers 4.36.2; those demo pins
were not used. This is the tested adapter-compatible environment, not a claim
to recreate the upstream demo's environment. No Gradio, rembg, PEFT, OpenCV,
xformers, torchvision or LightX2V was installed in the IC-Light environment.
Existing CUDA wheel archives and the compatible CPython 3.10 torch wheel were
reused. `wheel-reuse.json` records cache provenance; model files were not duplicated.

All adapter revision constants were checked before download:

| Asset | Exact revision |
| --- | --- |
| IC-Light source | `bcf3f29ca85be8a4686215f477b546f5030be8b7` |
| `stable-diffusion-v1-5/stable-diffusion-v1-5` | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` |
| `lllyasviel/ic-light`, `iclight_sd15_fc.safetensors` | `9cad1878695f546a7fb9eaca14e2a89131ba5ffe` |

The source checkout is `<project>/external/IC-Light` and is unmodified. Downloaded
only the SD1.5 UNet, VAE, text encoder, tokenizer, scheduler/processor configuration,
model index/card and the FC checkpoint/card. No monolithic SD checkpoint, alternate
precision variant, safety-checker weights, FBC weights or datasets were downloaded.
No matching weights were found in the inspected existing caches.

Hashes and selected filenames are locked in
[`configs/reproduction-phase4-models.json`](../configs/reproduction-phase4-models.json).
The FC checkpoint SHA-256 is
`a033fbaaa2f3f7859fa6a4477ee63ebbf9c116bf3569d5811856d2807f3468cd`.
Files occupy **5,985,828,534 bytes (~5.58 GiB)**: ~4.27 GB SD1.5 and ~1.72 GB
IC-Light. HF snapshots live in the project cache, with aliases under `models/`.
The new environment occupies ~5.4 GiB; the source checkout ~136 MiB. About 313 GiB
remained available on `/mnt/data` after setup.

IC-Light source has Apache-2.0 licensing. Both pinned model cards specify
**CreativeML OpenRAIL-M**; source licensing does not replace model-weight terms.
The IC-Light Hub API omitted the licence field, so the lock records its pinned
README YAML as the licence source.

### Adapter behavior and compatibility findings

Used `adapters/iclight_sd15_fc.py` directly. The upstream checkout is checked for
provenance, but its Gradio app is not imported. The adapter implements the 8-channel
UNet input extension, adds the FC offset weights, encodes the complete source
image as a VAE latent condition, then executes two DDIM passes. The two pipelines
share their UNet, VAE and scheduler. No background-removal preprocessing was added.

| Parameter | Actual control |
| --- | --- |
| `ICLIGHT_ROOT`, `ICLIGHT_BASE_MODEL_PATH`, `ICLIGHT_MODEL_PATH` | Environment paths; harness verifies revisions/hashes |
| `ICLIGHT_PORT`, `ICLIGHT_OUTPUT_DIR` | Environment; tested port 8002, outputs under experiment |
| Bind address | Adapter hardcodes `127.0.0.1` |
| Image path, prompt, negative prompt, seed | HTTP request fields |
| Precision / device / scheduler | Hardcoded float16 / CUDA / DDIM |
| Resolution | Source width/height rounded down to multiples of 8, minimum 8; no arbitrary resolution override |
| `highres_scale` | Request field, but must equal **1.0** |
| `num_inference_steps` | Request field, but must equal **25** |
| `highres_steps` | Request field, but must equal **20** |
| `highres_denoise` | Request field, restricted to **0.30** or **0.22**; original Global dispatch uses 0.22 for rain |
| CFG / eta / images per request | Not exposed by adapter; pinned Diffusers defaults **7.5 / 0.0 / 1** |
| Safety checker | Disabled by existing adapter (`safety_checker=None`) |
| HTTP timeout | Existing client `ICLIGHT_API_TIMEOUT`, default/tested **300 s** |

There is a subtle distinction between `highres_steps=20` and actual execution:
the adapter passes `int(20 / strength)` to img2img (66 for 0.30, 90 for 0.22).
The pinned Diffusers strength logic then executes **19** denoising timesteps in
either case, after the 25-step first pass. `effective-sampling.json` records the
actual scheduler timesteps. This existing rounding behavior was not corrected.

Two setup/documentation issues were resolved without production-code changes:

1. The adapter's `_required_path()` resolves symlinks before checking the FC
   filename. A normal HF snapshot symlink resolves to a hash-named blob and fails
   readiness. A **hard link** at `<project>/models/iclight_sd15_fc.safetensors`
   exposes the exact same inode/bytes with the required basename. No weight copy,
   conversion or adapter patch was needed. The initial failed probe is retained
   as `initial-probe*`; subsequent local loading and filename/hash checks pass.
2. `docs/API_CONTRACTS.md` showed 20 initial steps, which the adapter rejects.
   Corrected that example to **25**; a real request with 20 returned HTTP 422.

The adapter's source check only reports an unmatched commit as `None`; it does
not itself enforce every provenance claim in the documentation. The smoke harness
therefore verifies source HEAD and all downloaded hashes before starting it.
The source is pinned and valid in every successful test.

### HTTP validation and experimental protocol

The existing two-service launcher always starts both generators, so it was not
used. The smoke harness starts only the IC-Light adapter in its own environment,
with a **300-second readiness deadline**, and terminates only its owned subprocess.
It refuses an occupied port instead of killing another service. Service startup
and inference set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` after download.
The adapter itself does not read `.env`; the harness reads it and passes resolved
paths into the child environment. Auto-start remains disabled for both generators.

The independent probe validated:

- `/health`: HTTP 200, `model_loaded=true`, `generator_ready=true`, correct source
  commit and declared model revisions. A previous 200/error health response was
  correctly treated as failure rather than readiness.
- `/generate`: valid frozen prompt returned an existing RGB PNG via `result_path`;
  invalid step count returned **422**, nonexistent input path returned **400**.
- The first real probe generated a 960x536 image from a 960x540 source in **7.13 s**.
  The full harness also exercised 1024x768 sources without resizing them smaller.
- The unchanged `ICLightGenerator` writes a temporary JPEG at quality 95, sends
  its shared filesystem path, reads the returned PNG and removes its temporary
  JPEG. The harness verifies input existence during the request and cleanup
  afterward; request JSON, input hash/encoding and responses are recorded.

The main diagnostic run used three existing source images (one Bonn and two
Freiburg scenes) and all five original Global conditions: overcast, fog, rain,
snow, night. Fifteen unique candidates use seeds 1000–1014. Prompts are generated
once by the existing `build_structured_prompt()` and
`ensure_global_iclight_constraints()` rules, saved in `frozen-prompts.json`, then
held fixed. The original `global_negative_prompt()` is used. No planner, scene
eligibility restriction or reflection is applied to this diagnostic weather sweep.
It is deliberately distinct from normal planner-selected Global execution.

GPU residency is sequential: generate the frozen candidates, stop IC-Light,
load real verification, release those models, run Qwen, unload Qwen, restart
IC-Light for the live candidate, then stop it and verify. No OOM occurred and no
precision, resolution, checkpoint or sampling change was needed. Concurrent
residency of all three components was not tested or claimed infeasible.

### Numerical results, repeatability and live integration

The original Global policy remains **geometry >=0.78 AND diversity >=0.15**.
Real CLIP and SuperPoint–LightGlue use the Phase 3 models/configuration. Matcher
construction fails explicitly on error; no SIFT fallback was used.

**6/15 unique frozen candidates passed (40%).** Every geometry score passed;
all nine rejections were below the diversity threshold. Weather counts:

| Condition | Accepted / tested |
| --- | --- |
| Overcast | 1/3 |
| Fog | 2/3 |
| Rain | 0/3 |
| Snow | 2/3 |
| Night | 1/3 |

Representative results (the CSV includes all candidates):

| Candidate | Geometry | Diversity | Result |
| --- | ---: | ---: | --- |
| Bonn overcast, seed 1000 | 0.9941 | 0.1572 | Accepted |
| Bonn fog, seed 1001 | 0.9902 | 0.2996 | Accepted |
| Bonn rain, seed 1002 | 0.9939 | 0.1379 | Rejected |
| Freiburg open-road fog, seed 1006 | 0.9846 | 0.1443 | Rejected |
| Freiburg tree-lined snow, seed 1013 | 0.9963 | 0.1616 | Accepted |
| Live Qwen Global overcast, seed 4242 | 0.9958 | 0.1700 | Accepted |

The repeat used exactly the same Bonn source, serialized JPEG bytes, frozen prompt,
negative prompt, sampling settings and seed 1000 after the 15-candidate sweep.
PNG hashes differed. Mean absolute RGB-channel difference was **0.1954/255**,
maximum **18/255**, and **39.83%** of pixels differed in at least one channel.
The repeat also passed (geometry 0.9949, diversity 0.1586). This measures small
numerical variation; it does not establish bitwise determinism or its cause.
No deterministic-kernel settings were changed to improve the result.

The separate live test used `qwen3-vl:4b-instruct` through the Phase 2 client and
its unchanged instructions. Qwen scored weather/occlusion 0.8/0.8; the unmodified
scheduler selected **Global**, and the existing rules selected **overcast**.
The harness called the original `plan_image()` → `_generate()` → `evaluate()`
interfaces sequentially, with reflection disabled. It did not force a route,
rewrite a prompt, or send Local/Dual requests to IC-Light. Raw Qwen responses and
the full decision are retained. The live record is explicitly `frozen_prompt=false`.
This validates the real component chain, not a full `run.py` dataset job or
its manifest/resume machinery. Those orchestration features were not retested here.

Main-run output images retain the service's PNG bytes and dimensions. Acceptance
and rejection directories are hard links to those originals, not recompressed
copies. The harness does not perform `run_path()`'s final resize/JPEG serialization;
it verifies the raw generator candidate, as that method does before saving its
final output. Main evidence contains 17 candidates (15 unique + repeat + live),
plus the separate initial successful service probe.

### Resource measurements and observed limits

| Measurement | Observed value |
| --- | --- |
| Adapter process start to readiness | 5.04 s initial main run; 5.05 s restart; earlier probe 6.05 s |
| 960x536 generation | 6.75–7.00 s for the five unique candidates |
| 1024x768 generation | 10.94–11.09 s |
| Warm generation median, mixed resolutions | 10.99 s (first generation excluded) |
| Verification median | 0.101 s; first verification 0.572 s |
| Verifier model initialization | 1.89 s first load, 0.66 s reload |
| Peak sampled total GPU memory | **6198 MiB** during frozen generation |
| Peak sampled system RAM used | **19748 MiB**; baseline 13133 MiB |

Readiness includes imports, model loading and health polling; weights/OS caches
were already warm. The sampler polls at ~0.5 s plus query overhead. GPU and RAM
figures are observed system-wide peaks, not exact/model-only maxima. The initial
GPU baseline was 172 MiB; CUDA execution follows the unchanged adapter's explicit
CUDA placement. OpenCV verification includes CPU work. Per-stage summaries and
raw samples are in `final-checks.json` and `run-01/resources.jsonl`.

Important baseline limitations were retained:

- **Prompt truncation:** SD1.5's CLIP tokenizer accepts 77 tokens. Existing positive
  prompts were overcast 70, fog 73, rain **105**, snow **97**, night **88**; the
  negative prompt had 74. Diffusers truncated rain/snow/night tails, including
  some preservation/forbidden-change clauses. Exact dropped text and service
  warnings are saved. Prompts were not shortened or reweighted.
- The parameter named `highres_steps=20` produces 19 effective img2img steps,
  as described above; this was preserved rather than silently adjusted.
- Visual inspection shows variable weather fidelity: rain often resembles
  overcast lighting, several night outputs remain bright, and some outputs
  become strongly desaturated or have stylized skies. Passing two numerical
  thresholds is not validation of weather semantics or every facade detail.
- The 40% figure comes from three deliberately selected scenes and one seed per
  condition. It is not a dataset-level reproduction result. No threshold tuning
  or selection rerun was used to increase it.

All **16 existing unit tests passed**. `pip check` passed in **both environments**.
All 71 reproduction-environment versions were preserved. Source/input/output
hash checks passed. The adapter was stopped after testing; Ollama had no resident
models left, and no Ollama model files were removed. The checkpoint hard-link
workaround is configuration/storage-only, so no production compatibility patch
or additional production regression test was needed.

### Repeat the run or provision this environment

Existing installation, from the repository root in Bash:

```bash
source configs/reproduction.env.sh
"$ADAPTVPR_REPRO_ENV/bin/python" scripts/phase4_smoke.py \
  --sources "$ADAPTVPR_PROJECT_ROOT/experiments/phase4-iclight/sources.json" \
  --output "$ADAPTVPR_PROJECT_ROOT/experiments/phase4-iclight/run-repeat"
```

Use a new output directory. A custom source manifest is a JSON list of
`{"id":"scene_name","path":"/existing/image.jpg"}` entries; relative paths
resolve beside the manifest. Three sources produce 15 unique frozen candidates,
one repeat and one live attempt. `--skip-live-planner` explicitly limits the run
to frozen diagnostics; `--iclight-python` overrides the isolated interpreter.
Readiness has a finite configurable timeout. The script owns and stops its
IC-Light subprocesses, unloads resident Ollama models from memory, and never
installs packages or downloads models. Main-source dimensions are preserved
apart from the adapter's required multiple-of-eight rounding.

For a **new** environment only (do not recreate the existing prefix):

```bash
source configs/reproduction.env.sh
ic_env="$ADAPTVPR_PROJECT_ROOT/environments/adaptvpr-iclight"
conda create --prefix "$ic_env" --override-channels -c defaults python=3.10.22 pip=26.2.2 -y
pins=configs/reproduction-phase4-iclight-linux-x86_64-py310.constraints.txt
# Optional offline reuse, when the validated wheel links exist:
"$ic_env/bin/python" -m pip install --no-index --no-deps -c "$pins" \
  "$ADAPTVPR_PROJECT_ROOT"/cache/reused-wheels/nvidia*.whl
"$ic_env/bin/python" -m pip install -c "$pins" torch==2.6.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
"$ic_env/bin/python" -m pip install -r "$pins"
"$ic_env/bin/python" -m pip check
# New checkout only:
# git clone https://github.com/lllyasviel/IC-Light.git "$ADAPTVPR_PROJECT_ROOT/external/IC-Light"
# git -C "$ADAPTVPR_PROJECT_ROOT/external/IC-Light" checkout bcf3f29ca85be8a4686215f477b546f5030be8b7
```

Download only the locked model files using the existing reproduction environment:

```bash
"$ADAPTVPR_REPRO_ENV/bin/python" - <<'PY'
import json, os
from pathlib import Path
from huggingface_hub import snapshot_download
project = Path(os.environ['ADAPTVPR_PROJECT_ROOT'])
lock = json.loads(Path('configs/reproduction-phase4-models.json').read_text())
for model in lock['models']:
    snapshot = Path(snapshot_download(model['id'], revision=model['revision'],
                     allow_patterns=[f['path'] for f in model['files']]))
    alias = project / 'models' / ('stable-diffusion-v1-5' if model['key'] == 'sd15' else 'ic-light')
    if not alias.exists():
        alias.symlink_to(snapshot, target_is_directory=True)
    if model['key'] == 'iclight':
        named = project / 'models/iclight_sd15_fc.safetensors'
        if not named.exists():
            os.link((snapshot / named.name).resolve(), named)
PY
```

Local `.env` values (preserve all Phase 2/3 settings):

```dotenv
ICLIGHT_ROOT=../external/IC-Light
ICLIGHT_BASE_MODEL_PATH=../models/stable-diffusion-v1-5
ICLIGHT_MODEL_PATH=../models/iclight_sd15_fc.safetensors
ICLIGHT_API_URL=http://127.0.0.1:8002/generate
ICLIGHT_AUTO_START=0
LIGHTX2V_AUTO_START=0
```

Evidence includes model/environment installation reports, conda explicit spec,
wheel reuse and hard-link records, both service probes, original/failed probe
logs, `runtime-contract.json`, `effective-sampling.json`, `prompt-tokenization.json`,
tests/pip logs, preservation checks, and per-run service logs, frozen prompts,
HTTP exchanges, live planner responses, numerical CSV/JSONL, PNG outputs,
comparison panels (including rejections), reproducibility and resource records.

No blocker remains for the tested **sequential laptop Global path**. Concurrent
all-model residency, full real CLI dataset runs, LightX2V Local/Dual generation,
real reflection repair and ARM64/HPC deployment remain unvalidated. The isolated
CUDA wheel lock is Linux x86-64 specific.

## HPC handover: next deployment task

Phases 1–4 are complete: the isolated environment and mock baseline, real Qwen
planner, independent real verification, and sequential real IC-Light Global
path have been validated. Results and repeat commands remain in the sections
above; the existing Linux x86-64 environment locks are not ARM64 deployment locks.

Phase 5A preparation is recorded in [PHASE5A_FINDINGS.md](PHASE5A_FINDINGS.md),
including exact LightX2V/model pins, proposed commands and resource estimates.
No LightX2V installation or Arrhenius inference has been validated. Real Local/Dual
generation, full real dataset runs and reflection repair remain outstanding.

The next task is to provision and validate the pinned LightX2V adapter on one
Arrhenius GPU using a native ARM64 Apptainer environment. First confirm the node's
GPU memory and driver, resolve the ARM64 `decord` dependency, and record a tested
container/dependency lock. Then validate imports and readiness before one real
image-edit request, preserving the original generation settings. Co-locate the
client and service with identical shared paths; HTTP tunneling alone does not
transfer their image files. Record measured memory, latency and output evidence
before expanding to Local/Dual integration. The Phase 5A commands and capacity
estimates are provisional, not a tested deployment recipe.

## Phase 5B.2: Arrhenius ARM64 LightX2V environment

Use the Disk project root as `P`, its checkout as `R="$P/AdaptVPR_forked"`,
and `/nobackup/proj/flash/naiss2025-22-1460/personal/amanuels/environment_aware_vpr` as `F`.
Keep source checkouts and
`experiments/phase5b2` on Disk. Keep staged inputs and caches under `$F/cache`.
Use compute-node local scratch for the expanded root filesystem.

The NVIDIA 25.03 manifest resolves to ARM64 digest
`sha256:fd85ecca9dc831abce5fec544bd861509fc900c4863562fc998bb93da52ccc3e`.
The login-node conversion staged the OCI layers on Flash before its
compression process was killed. The native job reuses those layers.
The recipe preserves NVIDIA's torch and torchvision, builds TorchAudio 2.7.0
against the bundled torch ABI, and builds Decord 0.6.0 against FFmpeg 4.4.6.
LightX2V's SPDX metadata requires setuptools 80.9.0 and packaging 24.2 in
this base. The build pins the HF libraries used by the image encoder.

```bash
export P R F
# First-time source setup. Reuse these checkouts on subsequent builds.
git clone --no-checkout https://github.com/ModelTC/LightX2V.git "$P/external/LightX2V"
git -C "$P/external/LightX2V" fetch --depth=1 origin 522609ecc121b49c20d201b3f00c3dc052821bce
git clone --branch v0.6.0 --depth=1 --recurse-submodules https://github.com/dmlc/decord.git "$P/external/decord"
git clone --branch v2.7.0 --depth=1 https://github.com/pytorch/audio.git "$P/external/torchaudio"
mkdir -p "$F"/{cache/apptainer,tmp,generated} "$P/experiments/phase5b2"
export APPTAINER_CACHEDIR="$F/cache/apptainer"
git -C "$P/external/LightX2V" archive --format=tar.gz \
  522609ecc121b49c20d201b3f00c3dc052821bce >"$F/cache/lightx2v-522609e.tar.gz"
test "$(git -C "$P/external/decord" rev-parse HEAD)" = 6a3617cef035535193f390f86399dde139fa2a53
tar --exclude=.git -czf "$F/cache/decord-6a3617c.tar.gz" -C "$P/external/decord" .
git -C "$P/external/torchaudio" archive --format=tar.gz \
  654fee8fd17784271be1637eac1293fd834b4e9a >"$F/cache/torchaudio-v2.7.0.tar.gz"
curl -fLSs -o "$F/cache/ffmpeg-4.4.6.tar.xz" https://ffmpeg.org/releases/ffmpeg-4.4.6.tar.xz
```

Request the native build with `-A naiss2026-4-2032-gpu -p gpu --gpus=1
--mem=64G -c 16 -t 01:00:00`. Confirm at least 55 GiB of free local scratch:

```bash
cd "$R"
export APPTAINER_TMPDIR="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/adaptvpr-build.XXXXXXXX")"
apptainer build --fakeroot --mksquashfs-args '-comp zstd -processors 8 -mem 2G' \
  --build-arg LIGHTX2V_ARCHIVE="$F/cache/lightx2v-522609e.tar.gz" \
  --build-arg TORCHAUDIO_ARCHIVE="$F/cache/torchaudio-v2.7.0.tar.gz" \
  --build-arg DECORD_ARCHIVE="$F/cache/decord-6a3617c.tar.gz" \
  --build-arg FFMPEG_ARCHIVE="$F/cache/ffmpeg-4.4.6.tar.xz" \
  "$P/containers/lightx2v-arm64.sif" scripts/lightx2v-arm64.def
```

In a validation allocation with `-A naiss2026-4-2032-gpu -p gpu --gpus=1
--mem=48G -c 16 -t 00:15:00`:

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
  export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
apptainer exec --cleanenv --nv --bind "$R:$R:ro" --bind "$F:$F" \
  --env "HF_HUB_OFFLINE=1,PYTHONDONTWRITEBYTECODE=1,MAX_JOBS=8,TORCH_EXTENSIONS_DIR=$F/cache/torch-extensions,XDG_CACHE_HOME=$F/cache/xdg,HF_HOME=$F/cache/huggingface" \
  "$P/containers/lightx2v-arm64.sif" python -u "$R/scripts/validate_lightx2v_arm64.py"
```

The smoke test checks CUDA BF16 SDPA, native imports, both LightX2V imports,
and pip consistency without loading model weights. Build and validation
output belong under `$P/experiments/phase5b2`.

Validated on 2026-12-14. Build job 6668454 and validation job 6668455
both exited successfully. The ARM64 SIF at `$P/containers/lightx2v-arm64.sif`
is 10,207,559,680 bytes (9.51 GiB). The validation node reported a GH200
with 97,871 MiB of VRAM and driver 580.196.11. Apptainer 1.6.0 ran Python
3.12.3, PyTorch 2.7.0a0+7c8ec84dab.nv25.03, and CUDA 12.8.

CUDA BF16 SDPA, `LightX2VPipeline`, the existing adapter and its source
revision check, native imports, and `pip check` passed. Native imports
reported Decord 0.6.0, TorchAudio 2.7.0, TorchVision 0.22.0a0, PyAV 19.1.0,
and NGC OpenCV 4.10.0. The `opencv-python` 4.11.0.86 wheel satisfied the upstream
package requirement; the runtime imported the NGC binding. Optional FlashAttention
and SageAttention warnings do not block the configured torch SDPA path.
All 16 repository unit tests passed on Python 3.13.5. Logs are in
`$P/experiments/phase5b2`, and the package snapshot is
`/opt/lightx2v-pip-freeze.txt` inside the SIF. Model acquisition and
image-edit inference remain for the next phase.

## Phase 5B.3 and minimal Phase 5C on Arrhenius

The Disk model directories are `$P/models/Qwen-Image-Edit-2511` and
`$P/models/Qwen-Image-Edit-2511-Lightning`. Acquisition used the pinned
Hub revisions in Phase 5A and fetched only the base model components and
the four-step BF16 LoRA. All 34 files (58,570,062,990 bytes) passed their
Hub SHA-256 or Git blob hash checks. Both shard indexes resolved locally.
See `$P/experiments/phase5b3/checkpoint-manifest.json` and `checkpoints.log`.

The frozen input manifest in that directory records the original prompt
builder output, production negative prompt, source hash, and seed for one
Bonn Local vehicle edit (42) and one Freiburg Dual rain + vehicle edit (43).
The smoke client uses the existing HTTP adapter, JPEG quality 95 requests,
and the production client's Lanczos pairing at source resolution. Raw adapter
outputs and source/generated pairs are kept on Flash. Disk retains the manifest,
load and request timings, resource trace, and service logs.

From the repository, after verifying the checkpoint manifest:

```bash
export ADAPTVPR_PROJECT_ROOT="$P" ADAPTVPR_FLASH_ROOT="$F"
mkdir -p "$P/experiments/phase5c"
sbatch --output="$P/experiments/phase5c/slurm-%j.log" scripts/phase5c_lightx2v.sbatch
```

The job uses the validated ARM64 SIF with offline model loading, one GH200,
120 GiB host RAM, 16 CPUs, and a two-hour limit. Block offload, BF16, four
steps, guidance 1.0, static LoRA at strength 1.0, adaptive resizing, and
`torch_sdpa` match the reference adapter configuration.

Job 6671735 completed with exit 0 on 2026-12-14 using the existing SIF.
Readiness took 904.20 s, including 888.17 s in the model loader. The adapter
applied all 720 LoRA adjustments. The Local HTTP request took 12.56 s and the
Dual request 4.35 s. Peak sampled GPU usage was 20,231 MiB, and the adapter's
host RSS high-water mark was 72,893,824 KiB (69.52 GiB). Both requests returned
HTTP 200 and produced valid PNGs. The Local edit changed multiple street
participants and parked vehicles. The Dual edit added heavy rain and a truck.
Formal geometry and edit verification remain pending on the laptop.

See `$P/experiments/phase5c/6671735/results.json` for prompts, seeds, timings,
artifact hashes, and output paths, and its `resources.csv` for sampled memory.
Flash pairs and raw outputs are in `$F/generated/phase5c/6671735`. Apptainer
logged a squashfuse timeout and bus error during teardown after both outputs
were saved and the adapter shut down. Slurm completed with exit 0.
All 16 repository unit tests passed.

## Phase 6A: core, verification, IC-Light and planner on Arrhenius

The Phase 5B.2 SIF supplies Python 3.12.3, PyTorch 2.7.0a0, CUDA 12.8,
Transformers 4.57.6, Diffusers 0.36.0 and the matching TorchVision.
The job creates a small system-site-packages venv at
`$P/environments/phase6a-arm64` inside that image. Install only the entries in
`configs/reproduction-phase6a-arm64.requirements.txt`, selected from the
Phase 1/3 locks. Use the venv through the same SIF that created it.
IC-Light uses the SIF's Diffusers 0.36.0 and Accelerate 1.16.0, versus
0.32.2 and 1.2.1 on the laptop. The adapter still uses FP16 and DDIM.

Resolve the locked Hub paths at their exact commits and verify SHA-256 using
`configs/reproduction-phase3-models.json` and
`configs/reproduction-phase4-models.json`. Store the selected snapshots
under `$P/models/{clip-vit-base-patch32,stable-diffusion-v1-5,ic-light}`,
and the two matcher release files under `$P/models/torch/hub/checkpoints`
with their locked filenames. Use the VisMatch, LightGlue and IC-Light source
commits from Phases 3 and 4. Acquisition evidence is in `$P/experiments/phase6a`.

Extract the official Ollama 0.40.16 Linux ARM64 tarball under
`$P/external/ollama-0.40.16`. Use `OLLAMA_MODELS=$P/models/ollama` and the
`qwen3-vl:4b-instruct` manifest whose SHA-256 is
`84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318`.
Its content-addressed blobs match the laptop's Q4_K_M model, so the
backend, weights, quantization and OpenAI-compatible API are shared.

With `P` and `F` set as above, stage the wheels and submit from the repository:

```bash
export ADAPTVPR_PROJECT_ROOT="$P" ADAPTVPR_FLASH_ROOT="$F"
python -m pip download --only-binary=:all: --no-deps --python-version 3.12 \
  --implementation cp --abi cp312 --platform manylinux2014_aarch64 \
  --platform manylinux_2_28_aarch64 --dest "$F/cache/phase6a/wheels" \
  -r configs/reproduction-phase6a-arm64.requirements.txt
mkdir -p "$P/experiments/phase6a"
sbatch --output="$P/experiments/phase6a/slurm-%j.log" scripts/phase6a.sbatch
```

The job runs the verifier, IC-Light and planner sequentially with one existing
Phase 5C pair. Set `ADAPTVPR_PHASE6A_PAIR` to a directory with `local-source.jpg`
and `local-generated.png` to validate a different existing pair.

GH200 job 6763615 completed with exit 0 on 2026-12-15. The added venv was
43 MiB and `pip check` passed. The core CLI loaded and its planning-only
agent used the real OpenAI-compatible client. Strict CUDA verification on
the existing Phase 5C Local pair returned 1,239 inliers from 1,240 matches
(`s_geo=0.99919`, `s_div=0.07922`). SuperPoint and LightGlue both executed
on CUDA, and CLIP used the reference slow image processor. The offline
VisMatch metadata lookup warned about its optional Hub snapshot.

The FP16 IC-Light adapter returned a 960×536 PNG in 2.23 s for the frozen
Global overcast request. Ollama served one real image request in 85.15 s
including model initialization and returned schema-valid JSON. The core
agent selected Global without invoking a generator. Ollama used CUDA 13
with all 37 layers on the GH200. Its auto-selected 262,144-token context
used 43.09 GB of VRAM, compared with the laptop's 4,096-token context.
The resident digest and Q4_K_M quantization matched the laptop lock.

The job evidence, full package snapshot and component results are under
`$P/experiments/phase6a/6763615`. The IC-Light output is under
`$F/generated/phase6a/6763615`. All 16 repository unit tests passed.

## Phase 6B: real pipeline integration on Arrhenius

From the repository, with the established Disk and Flash roots:

```bash
export ADAPTVPR_PROJECT_ROOT="$P" ADAPTVPR_FLASH_ROOT="$F"
mkdir -p "$P/experiments/phase6b"
sbatch --output="$P/experiments/phase6b/slurm-%j.log" scripts/phase6b.sbatch
```

The job reuses the Phase 5B.2 SIF, Phase 6A venv and locked checkpoints.
It starts the two adapters and local Ollama in one allocation. Set the
server's `OLLAMA_CONTEXT_LENGTH=4096` and check its actual context, digest and
VRAM via `/api/ps` after the genuine planner request.

One production `SceneAugmentAgent.run_path` instance runs the live request
first, then three frozen entries (Bonn fog Global, Bonn vehicle Local,
Freiburg rain + vehicle Dual). The live request reuses the Bonn Local
source without passing a route or prompt. The Local and Dual prompt strings
come from Phase 5C. The Global prompt uses the original Global guard.
Production derives generation seeds from the run seed and sample ID and
records the actual seeds in `reflection_rounds`. Mock and reflection are
disabled. The verifier is initialized with strict CUDA SuperPoint–LightGlue
as in Phase 6A, bypassing its fallback loader. The production record and
accepted-manifest writers operate on Disk evidence while images are on Flash.

Job 6764362 completed with exit 0 on 2026-12-15. Ollama reported the
locked model at 4,096 tokens, fully resident on the GPU at 3,571,890,257
bytes. One schema-valid live request selected Local. LightX2V loaded once
(974.43 s) and handled three requests. IC-Light and the CUDA verifier also
loaded once. The existing matcher metadata lookup warning was non-blocking.

| Sample | Route | Generation (s) | s_geo | s_div | Accepted |
| --- | --- | ---: | ---: | ---: | --- |
| Live | Local | 10.41 | 0.99503 | 0.05814 | No |
| Frozen Bonn fog | Global | 2.45 | 0.99600 | 0.07926 | No |
| Frozen Bonn vehicle | Local | 4.03 | 0.98087 | 0.05447 | No |
| Frozen Freiburg rain + vehicle | Dual | 4.22 | 0.92910 | 0.27810 | Yes |

All four images decoded at source resolution and the acceptance decisions
matched the production thresholds. The accepted manifest contained the
Dual image only. Peak sampled GPU usage was 33,233 MiB. Peak summed host
RSS across the pipeline process tree was 75.65 GiB. Three rejections were
due to diversity scores. There were no integration or teardown errors.

Records, the accepted manifest, planner response and memory trace are in
`$P/experiments/phase6b/6764362`. Images are in `$F/generated/phase6b/6764362`.
All 16 repository unit tests passed.

## Phase 6C: original reflection and regeneration on Arrhenius

From the repository, using the Phase 6B Disk and Flash roots:

```bash
export ADAPTVPR_PROJECT_ROOT="$P" ADAPTVPR_FLASH_ROOT="$F"
mkdir -p "$P/experiments/phase6c"
sbatch --job-name=adaptvpr-phase6c --output="$P/experiments/phase6c/slurm-%j.log" \
  scripts/phase6b.sbatch phase6c
```

The previous allocation was complete, so this run reused its configuration
in one new allocation. It starts LightX2V and Ollama at the Phase 6B settings,
and initializes the strict CUDA verifier once. IC-Light is unused by
Local/Dual reflection. Both rejected Local round-one JPEGs, their exact
prompts, original seeds and recorded scores are reused from job 6764362.
A bounded screen of at most three production Dual candidates supplies one
new round one. The production controller processes each rejection with up
to three regenerations and independently sampled, recorded reflection seeds.

The evidence records the two ordered image payload hashes from each actual
rewrite request, and the original-source JPEG hash from each generation
request. The CSV includes all timings and decisions. The JSON traces retain
the VLM replies, diagnostic feedback and original rewrite contracts. Reused
round-one timings are from Phase 6B. The CSV and traces are on Disk, and
the round images and comparison panels are on Flash.

Job 6769538 completed in 20:04 with exit 0. Its first Dual screen candidate
(Freiburg overcast + vehicle, seed 433226888) was rejected at
`s_geo=0.99883`, `s_div=0.16339`. The two Local cases exhausted their
three reflections. Their best diversities were 0.05814 (live, initial) and
0.08205 (frozen, round 4) against 0.09. Dual passed on reflection 3
(overall round 4, seed 437118558) at `s_geo=0.9897`, `s_div=0.24883`.
Acceptance occurred at the retry limit, so an earlier acceptance exit was
not exercised.

All nine rewrite HTTP requests carried the original image followed by the
failed candidate. All nine regeneration requests carried the unchanged
original-source JPEG. Ollama truncated the second Dual rewrite at the
4,096-token context limit. Its partial JSON triggered the production
round-contract handling. That regeneration was rejected, and the next
rewrite parsed and passed. No mock or SIFT fallback was used. Peak sampled
VRAM was 34,707 MiB and peak summed host RSS was 81.75 GiB. No teardown
errors were reported.

The twelve-round CSV, traces and results are in
`$P/experiments/phase6c/6769538`. Comparison panels and round JPEGs are under
`$F/generated/phase6c/6769538/{live,frozen-local,dual}`. All 16 unit tests passed.

## Phase 6D: original ten-image Quick Demo on Arrhenius

The original README invokes `tests/run_demo_10.py --gsvcities-root ROOT
--output OUTPUT`. Its unchanged `tests/demo_10.csv` lists ten Bangkok sources,
all available under the existing OpenVPRLab GSV-Cities root. The original
`tests/output/demo_*.png` files illustrate source/generated and reflection
progressions. The executable wrapper requires ten generated records and
coverage of Global, Local and Dual. Its defaults use automatic Qwen planning,
seed 0, and up to three reflections for Local/Dual.

From the repository, using the existing Phase 6B paths:

```bash
export ADAPTVPR_PROJECT_ROOT="$P" ADAPTVPR_FLASH_ROOT="$F"
mkdir -p "$P/experiments/phase6d"
sbatch --job-name=adaptvpr-phase6d --output="$P/experiments/phase6d/slurm-%j.log" \
  scripts/phase6b.sbatch phase6d
```

The phase uses the wrapper's original input staging and passes its original
arguments to `run.py`. The timing observer attaches the strict CUDA matcher
before generation, then records production planning, generation and
reflection times. Ollama runs at 4,096 tokens. The existing services and
verifier remain resident across the ten requests. The phase preserves the
wrapper's validation result even if the automatic planner selects Skip.
Acceptance rates use generated samples as the denominator, both before
and after reflection. Persistent records and the accepted manifest are on
Disk, and the original demo output tree and comparison panel are on Flash.

Job 6770746 processed all ten exact sources in 19:33 without substitutions.
Qwen marked demo rows 1, 5, 8 and 9 as bad images, so the production planner
skipped them. Three raw skip reasons repeated the schema placeholder. The
original demo command returned status 1 from `--require-generated` because
six of ten inputs generated. The reporting job exited 0 after saving the
outcome and the original command's status. All three generation routes ran.

| Route | Generated | Before reflection | After reflection |
| --- | ---: | ---: | ---: |
| Global | 2 | 1/2 (50%) | 1/2 (50%) |
| Local | 2 | 2/2 (100%) | 2/2 (100%) |
| Dual | 2 | 2/2 (100%) | 2/2 (100%) |
| Overall | 6 | 5/6 (83.3%) | 5/6 (83.3%) |

The only rejected image was Global overcast (demo 3, geometry 0.73944,
diversity 0.26762). All Local and Dual candidates passed round one, so
reflection was enabled and zero rounds ran. Total planning time was
104.17 s, generation 24.53 s and reflection 0 s. Peak device usage was
35,847 MiB and peak summed process-tree RSS was 78.75 GiB. Ollama reported
4,096 tokens and 3.57 GB resident on GPU. No router, generation or teardown
errors were reported.

The per-image summary CSV, full records and five-entry accepted manifest
are under `$P/experiments/phase6d/6770746`. The Flash image tree and
`demo-comparison.jpg` are under `$F/generated/phase6d/6770746`.

## Phase 6E: fixed 100-source production baseline on Arrhenius

The immutable input list is `$P/experiments/phase6e/input-manifest.json`.
Sampling seed **20261215** selects one existing image from each of 20
distinct place IDs per city in Bangkok, Boston, Buenos Aires, Lisbon and
Osaka. The ten exact Quick Demo filenames were excluded. The manifest
records the shuffled order, GSV-Cities relative path and source SHA-256.
The job uses ordinal symlink directories to retain that order and the
original filename and city. It does not duplicate source images or replace
skips or rejections.

From the repository, using the existing Phase 6B paths:

```bash
export ADAPTVPR_PROJECT_ROOT="$P" ADAPTVPR_FLASH_ROOT="$F"
sbatch --job-name=adaptvpr-phase6e --output="$P/experiments/phase6e/slurm-%j.log" \
  scripts/phase6b.sbatch phase6e
```

The same services, 4,096-token Ollama context and strict CUDA matcher
remain resident for the full production run. The public CLI uses seed 0,
automatic planning and up to three Local/Dual reflections. Per-sample
records, errors and VLM events are written incrementally to Disk. Images
and qualitative panels are on Flash. Before submission, Disk used
362.7/750 GiB and 1,440,286/1,000,000 files, with 59 days of write grace
remaining. Flash used 11.9/250 GiB and 475/100,000 files.

Acceptance rates use generated inputs as the denominator, yield uses
all 100 inputs, and recovery uses samples that entered reflection.
Reflection wall time includes regeneration and verification. The
separate reflection timer excludes regeneration, and reported
verification time overlaps with the reflection timers.

Job 6772368 completed in 30:56 with exit 0. The cohort yielded 38 accepted,
15 rejected and 47 skipped inputs, with 78 generated rounds and no execution
or teardown errors. No input was replaced. Reflection recovered 8 of 12
initial rejections that entered it, and four exhausted all retries.

| Route | Generated | Before reflection | After reflection |
| --- | ---: | ---: | ---: |
| Global | 18 | 7/18 (38.9%) | 7/18 (38.9%) |
| Local | 18 | 12/18 (66.7%) | 17/18 (94.4%) |
| Dual | 17 | 11/17 (64.7%) | 14/17 (82.4%) |
| Overall | 53 | 30/53 (56.6%) | 38/53 (71.7%) |

Accepted yield across all inputs was 38%. All 100 planning replies were
valid JSON. Ten of 175 reflection replies were both length-truncated and
malformed, with no VLM HTTP errors. The context remained 4,096 tokens.
LightX2V readiness took 952.33 s and agent/verifier initialization 11.26 s.
Planning took 307.34 s, generation 290.57 s, verification 58.90 s, and
reflection wall time 296.37 s (189.44 s excluding regeneration).
Peak sampled memory was 38,802 MiB GPU and 87.17 GiB summed host RSS.

The fixed manifest, sample and round CSVs, JSON summary, accepted manifest
and threshold scatter are in `$P/experiments/phase6e/6772368`. Images and
accepted/rejected panels are in `$F/generated/phase6e/6772368`.
