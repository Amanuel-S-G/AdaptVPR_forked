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
