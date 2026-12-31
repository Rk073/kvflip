"""
Run kvflip.py on a Modal A100. Keep this file next to kvflip.py, then:

  modal run modal_app.py::check                     GPU self-test, real cuSZp comparison, timing on Phi-3.5-mini
  modal run --detach modal_app.py::full             the full run (1,000 flips per target)
  modal volume get kvflip-results / ./modal_runs    download the results

Results and the model download are kept in the Modal volume "kvflip-results".
"""
import os
import subprocess
import time

import modal

PHI = "microsoft/Phi-3.5-mini-instruct"
USD_PER_SECOND = 0.000608 + 2 * 0.0000131 + 16 * 0.00000222   # A100 40 GB + 2 cores + 16 GiB, modal.com/pricing, Dec 2026

BUILD_CUSZP = (                                               # the group's own CUDA code, unmodified, built for the A100
    "cd /opt/cuSZp && nvcc -ccbin $(which x86_64-conda-linux-gnu-g++) -std=c++17 -O3 -shared -Xcompiler -fPIC "
    "-gencode arch=compute_80,code=sm_80 -Iinclude -Iinclude/cuSZp src/*.cu -o /opt/libcuSZp.so"
)

image = (
    modal.Image.micromamba(python_version="3.12")
    .apt_install("git")
    .micromamba_install("cuda-nvcc=12.6", "cuda-version=12.6", "cuda-cudart-dev", "cuda-cudart-static",
                        "gxx_linux-64=13", channels=["conda-forge"])
    .run_commands(
        "git clone https://github.com/szcompressor/cuSZp /opt/cuSZp && cd /opt/cuSZp && git checkout b5d880f",
        "git clone https://github.com/hyfshishen/LLMFI /opt/LLMFI && cd /opt/LLMFI && git checkout 6732b83",
        BUILD_CUSZP,
    )
    .uv_pip_install("torch", "transformers==5.27.1", "accelerate", "numpy")
    .env({"HF_HOME": "/vol/hf"})
    .add_local_file("kvflip.py", "/root/kvflip.py")
)
app = modal.App("kvflip", image=image)
vol = modal.Volume.from_name("kvflip-results", create_if_missing=True)
gpu = dict(gpu="A100-40GB", cpu=2, memory=16384, volumes={"/vol": vol})

KV = os.environ.get("KVFLIP", "/root/kvflip.py")
PROMPTS = os.environ.get("KVFLIP_PROMPTS", "/opt/LLMFI/boolq_2shot.jsonl")
OUT = os.environ.get("KVFLIP_OUT", "/vol")


def kv(*args):
    print("\n$ kvflip.py", *args, flush=True)
    return subprocess.run(["python", "-u", KV, *map(str, args)]).returncode


def need_gpu():
    """Stop at once instead of paying for a GPU while torch runs on the CPU."""
    test = "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'GPU found:', ok); sys.exit(not ok)"
    if subprocess.run(["python", "-c", test]).returncode:
        subprocess.run(["nvidia-smi"])
        raise SystemExit("torch cannot use the GPU. Send this output back.")


@app.function(**gpu, timeout=3600)
def check(model: str = PHI):
    need_gpu()
    if kv("selftest", "--out", "/tmp/selftest.jsonl"):
        raise SystemExit("Self-test failed. Stop here and send the output back.")
    if kv("cuda", "--lib", "/opt/libcuSZp.so"):
        print("The cuSZp comparison failed. Send the output back. Timing continues below.")
    out = f"{OUT}/timing.jsonl"
    if kv("run", "--model", model, "--prompts", PROMPTS, "--trials", 20, "--n-prompts", 5, "--out", out):
        raise SystemExit("The timing run failed. Send the output back.")
    vol.commit()
    print("\nNext: take the last s/trial above. Cost of the full run in dollars is about "
          f"5000 x s/trial x {USD_PER_SECOND:.6f}, for example ${5000 * USD_PER_SECOND:.2f} at 1 s/trial.")


@app.function(**gpu, timeout=6 * 3600)
def full(model: str = PHI, trials: int = 1000, n_prompts: int = 100, rel: float = 0.01, seed: int = 1):
    need_gpu()
    t = time.time()
    out = f"{OUT}/{model.split('/')[-1]}_rel{rel}_seed{seed}.jsonl"
    code = kv("run", "--model", model, "--prompts", PROMPTS, "--trials", trials, "--n-prompts", n_prompts,
              "--rel", rel, "--seed", seed, "--out", out)
    vol.commit()
    s = time.time() - t
    print(f"\nexit code {code}, {s / 3600:.2f} h, about ${s * USD_PER_SECOND:.2f}. Saved as {out}")
