"""Download the activation exports from the Hugging Face dataset into the layout the scripts expect.

    python scripts/download_activations.py --repo Rutabin/token-or-truth-activations [--models apertus ministral]

Places, for each model:
    experiments/reporting_task/activations/<hf_slug>/mmap/{pre_last,honest,false}.npy
    experiments/reporting_task/activations/<hf_slug>/forced_meta.jsonl
"""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"apertus": "swiss-ai__Apertus-8B-Instruct-2509", "ministral": "mistralai__Ministral-8B-Instruct-2410",
          "gemma": "google__gemma-2-9b-it", "qwen": "Qwen__Qwen2.5-7B-Instruct"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    patterns = [f"{MODELS[m]}/*" for m in a.models]
    snapshot_download(repo_id=a.repo, repo_type="dataset", allow_patterns=patterns,
                      local_dir=ROOT / "experiments" / "reporting_task" / "activations")
    print("done")

if __name__ == "__main__":
    main()
