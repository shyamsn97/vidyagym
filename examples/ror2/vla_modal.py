"""One bounded L4 pilot. Send only the selected G2 episode and return the artifacts."""

import argparse
import json
from pathlib import Path

import modal

from vidyagym.train.vla.smolvlm import MODEL, REVISION


app = modal.App("vidyagym-ror2-vla", include_source=False)
base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "torch==2.8.0",
        "transformers==5.17.0",
        "torchvision==0.23.0",
        "gymnasium>=1",
        "numpy>=1.26",
        "pydantic>=2.8",
        "pyyaml>=6",
        "typer>=0.12",
        "rich>=13",
        "safetensors>=0.5",
        "pillow==12.3.0",
        "num2words",
    )
    .env({"HF_HUB_DISABLE_XET": "1"})
    .run_commands(f"hf download {MODEL} --revision {REVISION} --exclude 'onnx/*'")
    .env({"HF_HUB_OFFLINE": "1"})
)
image = base.add_local_python_source("vidyagym").add_local_file(
    Path(__file__).with_name("overfit_vla.py"), "/root/examples/ror2/overfit_vla.py"
)


@app.function(image=image, gpu="L4", timeout=600, max_containers=1, scaledown_window=2, serialized=True)
def pilot(files, episode, steps):
    import subprocess
    import sys
    from tempfile import TemporaryDirectory

    import torch

    print("GPU:", torch.cuda.get_device_name(), flush=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        data, out = root / "data", root / "run"
        for name, blob in files.items():
            path = data / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(blob)
        cli = [sys.executable, "-u", "-m", "examples.ror2.overfit_vla"]
        subprocess.run(
            [
                *cli,
                "pilot",
                "--device",
                "cuda",
                "--data",
                data,
                "--episode",
                str(episode),
                "--out",
                out,
                "--steps",
                str(steps),
            ],
            check=True,
        )
        for path in out.rglob("*"):
            if path.is_file():
                yield str(path.relative_to(out)), path.read_bytes()
        # Reload from disk in a second process; re-encode real RGB at batch one.
        run = out / "full_centered" if (out / "full_centered").exists() else out / "full"
        subprocess.run([*cli, "replay", run, "--data", data, "--device", "cuda"], check=True)
        for path in run.glob("replay*"):
            yield str(path.relative_to(out)), path.read_bytes()


def main():
    from examples.ror2.overfit_vla import DATA, load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=9)
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()
    if not 1 <= args.steps <= 3000:
        parser.error("Choose 1–3000 updates per fit")
    clip = load(args.data, args.episode)
    print("Selected", clip.identity(), flush=True)
    # Use fixed paths, never mount the entire game or experiment directory.
    stem = f"ep_{args.episode:06d}"
    meta = args.data / "meta"
    rows = map(json.loads, (meta / "episodes.jsonl").read_text().splitlines())
    row = next(r for r in rows if r["episode_idx"] == args.episode)
    files = {
        "meta/info.json": (meta / "info.json").read_bytes(),
        "meta/episodes.jsonl": json.dumps(row).encode(),
    }
    for name in (f"data/{stem}.npz", f"videos/{stem}_agent_0.mp4"):
        files[name] = (args.data / name).read_bytes()
    args.out.mkdir(parents=True, exist_ok=False)
    with modal.enable_output(), app.run():
        for name, blob in pilot.remote_gen(files, args.episode, args.steps):
            path = args.out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
            print("Saved", path, flush=True)


if __name__ == "__main__":
    main()
