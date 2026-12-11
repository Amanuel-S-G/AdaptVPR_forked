# Phase 1 reproduction setup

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
