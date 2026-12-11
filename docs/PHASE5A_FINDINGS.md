# Phase 5A: LightX2V on Arrhenius — preparation only

Inspected 2026-12-11. No packages installed, weights downloaded, production files changed, or deployment scripts created. These are proposed commands, not a tested deployment. No Arrhenius session was available for runtime validation.

## Exact original implementation

Local sources: `adapters/lightx2v_qwen_image_edit.py:17–26,95–123`; `generation/lightx2v.py:32–85,120–177`; `docs/EXTERNAL_COMPONENTS.md:71`; `configs/default.env.example`; `adapters/requirements.txt`.

- Repository: https://github.com/ModelTC/LightX2V.git
- Commit: `522609ecc121b49c20d201b3f00c3dc052821bce`.
- Base: `Qwen/Qwen-Image-Edit-2511`, revision `6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9`.
- LoRA repository: `lightx2v/Qwen-Image-Edit-2511-Lightning`, revision `d74eba145674fd7e31b949324e148e21e7118abd`.
- LoRA file: `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors`.
- Model/task: `qwen-image-edit-2511` / `i2i`; BF16, four steps, guidance 1.0, LoRA strength 1.0, static merge, adaptive resizing, `torch_sdpa`.
- Default block CPU offload enabled; text encoder and VAE offload disabled. Keep this initial baseline. No quantization or alternative attention required by the adapter configuration.
- Pinned upstream `pipeline.py` exposes all methods and parameters used by the adapter. This verifies API shape, not successful runtime imports.

## Dependencies and architecture

Pinned upstream manifest: https://github.com/ModelTC/LightX2V/blob/522609ecc121b49c20d201b3f00c3dc052821bce/pyproject.toml

Python >=3.10; torch<=2.8.0; torchvision<=0.23.0; torchaudio<=2.8.0. Other declared dependencies: numpy, scipy, diffusers, transformers, tokenizers, tqdm, accelerate, safetensors, opencv-python, imageio, imageio-ffmpeg, einops, loguru, qtorch, ftfy, gradio, aiohttp, pydantic, prometheus-client, gguf, fastapi, uvicorn, PyJWT, requests, aio-pika, asyncpg>=0.27.0, aioboto3>=12.0.0, alibabacloud_dypnsapi20170525==1.2.2, redis==6.4.0, tos, decord, av, torchada>=0.1.10. Build: setuptools>=61, wheel, packaging, ninja. These mostly lack exact version pins; the source commit is not a reproducible dependency lock.

`requirements.txt` differs: adds packaging/ninja/torchao/langdetect>=1.0.9/sgl-kernel/zmq/jsonschema/pymongo/modelscope; omits av/torchada. Do not blindly combine both files. The pipeline eagerly imports many unrelated model runners, so a Qwen-only minimal dependency set cannot be assumed from its selected model.

Adapter requirements: fastapi>=0.110.0, uvicorn>=0.29.0, numpy>=1.23.0, Pillow>=9.0.0, safetensors>=0.4.0.

Pinned Dockerfiles use torch2.8/CUDA12.8 or torch2.6/CUDA12.4, but contain x86_64-specific library paths and numerous optional operator builds. They are not verified ARM recipes. The Dockerfile's external clones are often unpinned; do not treat it as a complete reproducible environment.

GH200 CUDA/BF16/SDPA is a suitable hardware target. Prefer native ARM64 Apptainer with an NVIDIA PyTorch base over rebuilding the laptop Conda environment. Proposed starting image: `nvcr.io/nvidia/pytorch:25.03-py3` (Python3.12, torch2.7.0a0+7c8ec84dab, CUDA12.8.1), subject to confirming its ARM64 manifest and local driver compatibility. It fits the declared torch upper bound, but is a proposed environment, not the upstream Dockerfile's exact build. Preserve its provided torch stack; account for `/etc/pip/constraint.txt` rather than allowing pip to replace it. Conda/Miniforge ARM64 remains possible, with more native-library setup; existing x86_64 environments cannot be copied.

Source: https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-03.html . Normally driver570+ for this CUDA release; NVIDIA documents selected older data-center driver compatibility paths. Verify the actual Arrhenius driver rather than using the laptop's reported CUDA version.

Confirmed blocker: PyPI decord0.6.0 exposes only x86_64 Linux/macOS and Windows wheels, no ARM64 wheel or sdist (https://pypi.org/pypi/decord/json). A separately pinned ARM64 source build with appropriate FFmpeg development libraries, or an already validated shared ARM build, is needed before ordinary dependency resolution succeeds. No decord source revision was selected or tested here. qtorch and other native/JIT imports need on-node validation. Optional attention/quantization operators should not be installed speculatively; SDPA/BF16 does not request them. Transitive eager imports may still require additional dependencies; an import smoke test must settle this.

## Capacity and allocation

HF metadata at the exact revisions reports approximately 57.7GB base files plus 849,608,296-byte LoRA: approximately 58.55GB total (54.5GiB). This is metadata inspection, not a weight download. Transformer shards alone are approximately40.86GB; text encoder approximately16.58GB.

Planning estimates, NOT measurements: default block offload approximately25–45GiB GPU working memory, approximately80–120GiB host RAM including transient copies; fully resident approximately65–90GiB GPU with resolution-dependent activations. Static LoRA merging and eager weight loading can cause higher peaks. Start with one GPU, 16 CPU cores, 120G host allocation, two hours for the first smoke test; increase host allocation if measurements require it. Reserve150–200GB project disk for weights, image/environment, build/cache space and outputs without duplicate model copies.

Current NAISS hardware page specifies 96GB HBM and128GB LPDDR per GH200, four GH200s/512GB host RAM per node, conflicting with the user's120GB GPU specification. Confirm using `nvidia-smi` and `scontrol show job` on the actual allocation.

Sources:
- https://www.naiss.se/resources/arrhenius-technical-description/
- https://user.naiss.se/arrhenius_hpc/job_management/scheduling/
- https://user.naiss.se/arrhenius_hpc/software_development/containers/

Use account ending `-gpu`, partition `gpu`. Do not specify `-N 1`: NAISS says explicitly setting `-N` allocates the whole node. One process/GPU is sufficient; the adapter does not enable upstream distributed inference and serializes generation requests.

## Proposed commands (not executed; installation is blocked until ARM dependencies are resolved)

Use `P` for a writable Arrhenius project directory, not the laptop path. All directories below must exist. `R` is the transferred reproduction-branch AdaptVPR checkout. Container pull/build must target ARM64, not an x86 login-node default. Verify registry architecture and record final image digest before deployment.

```bash
export P=/nobackup/proj/disk/ALLOCATION/environment_aware_vpr
export R="$P/AdaptVPR_forked"
export HF_HOME="$P/cache/huggingface"
export TORCH_HOME="$P/cache/torch"
export TORCH_EXTENSIONS_DIR="$P/cache/torch_extensions"
export PIP_CACHE_DIR="$P/cache/pip"
export APPTAINER_CACHEDIR="$P/cache/apptainer"
export APPTAINER_TMPDIR="$P/cache/tmp"
export TMPDIR="$P/cache/tmp"
git clone https://github.com/ModelTC/LightX2V.git "$P/external/LightX2V"
git -C "$P/external/LightX2V" checkout --detach 522609ecc121b49c20d201b3f00c3dc052821bce
apptainer pull --arch arm64 "$P/environments/lightx2v-base.sif" docker://nvcr.io/nvidia/pytorch:25.03-py3
```

Inside the native ARM container, use a project-local venv with system site-packages so NVIDIA's torch stays available. This is a preparatory installation outline, not an unconditional runnable recipe: first provide validated decord, then resolve/test dependencies and lock the result. ARM native build commands cannot yet be specified reliably without choosing and validating the missing dependency revisions.

```bash
python -m venv --system-site-packages "$P/environments/lightx2v-arm"
. "$P/environments/lightx2v-arm/bin/activate"
# Gate: install the validated ARM64 decord build here.
# Review dependency resolution against the container's existing constraints first.
python -m pip install -v -e "$P/external/LightX2V" -r "$R/adapters/requirements.txt"
python -m pip check
python -c 'from lightx2v import LightX2VPipeline; import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
```

Model acquisition later, using HF CLI supplied by huggingface-hub; use existing matching snapshots if available. These commands create one local model copy per target, not a second manual copy of a cached snapshot:

```bash
hf download Qwen/Qwen-Image-Edit-2511 --revision 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9 --local-dir "$P/models/Qwen-Image-Edit-2511"
hf download lightx2v/Qwen-Image-Edit-2511-Lightning Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors --revision d74eba145674fd7e31b949324e148e21e7118abd --local-dir "$P/models/Qwen-Image-Edit-2511-Lightning"
```

Environment and execution after installation succeeds:

```bash
export LIGHTX2V_ROOT="$P/external/LightX2V"
export LIGHTX2V_MODEL_PATH="$P/models/Qwen-Image-Edit-2511"
export LIGHTX2V_LORA_PATH="$P/models/Qwen-Image-Edit-2511-Lightning/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
export LIGHTX2V_OUTPUT_DIR="$P/experiments/phase5-lightx2v"
export LIGHTX2V_CPU_OFFLOAD=1 LIGHTX2V_PORT=8001
export LIGHTX2V_API_URL=http://127.0.0.1:8001/generate
export LIGHTX2V_AUTO_START=0 LIGHTX2V_READY_TIMEOUT=1200
export LIGHTX2V_API_TIMEOUT=1200 LIGHTX2V_API_RETRIES=1
export LIGHTX2V_INFER_STEPS=4 LIGHTX2V_GUIDANCE_SCALE=1.0
export ADAPTVPR_DISABLE_MOCK=1 PLATFORM=cuda
export HF_HUB_OFFLINE=1
salloc -A ALLOCATION-gpu -p gpu --gpus=1 -n 1 -c 16 --mem=120G -t 02:00:00
srun apptainer exec --nv --bind "$P:$P" "$P/environments/lightx2v-base.sif" "$P/environments/lightx2v-arm/bin/python" "$R/adapters/lightx2v_qwen_image_edit.py"
```

Do not overwrite Slurm's CUDA_VISIBLE_DEVICES. The venv is usable only inside the same base image it was built against. Preserve exact bind paths. The above runs the server in the foreground; run the client in the same allocated node/container namespace with the same project and TMPDIR mounts. No multi-GPU launch or torchrun is needed. The first job must check architecture, torch CUDA availability, `/health` ready flags, then one real `/generate` request with an actual image path, prompt, seed42, infer_steps4, guidance_scale1.0. HTTP200 from `/health` alone does not establish model readiness.

## AdaptVPR constraints and remaining gates

- No explicit ARM64 restriction or mismatched pipeline API found in the adapter. Source commit is enforced. Model revision values in health metadata are declared constants, not content-hash verification; acquire the pinned snapshots explicitly.
- Adapter main binds127.0.0.1 and does not load `.env`; export configuration. Client `.env` loading does not configure a separately launched server.
- Client sends a local temporary JPEG filename and expects a local result filename. Laptop-to-HPC HTTP/SSH tunneling alone cannot work; co-locate client/service with shared identical paths. Temporary files under a shared bound TMPDIR avoid separate container `/tmp` namespaces.
- Default automatic startup uses a placeholder script path; explicitly disable it. Default readiness timeout0 waits forever; set a finite timeout. API_RETRIES1 means one attempt;0 would make no request.
- No approved ARM image digest, tested dependency lock, decord build, on-node driver check or measured memory/latency yet. Those are deployment gates; do not claim turnkey compatibility or replace the pinned implementation to bypass them.
