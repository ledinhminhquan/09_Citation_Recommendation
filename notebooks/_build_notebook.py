"""Generate the H100 AUTOPILOT Colab notebook as valid .ipynb JSON.

Run:  python notebooks/_build_notebook.py
Produces: notebooks/Citation_Recommendation_Colab_Training_H100_AUTOPILOT.ipynb

Building the notebook from a Python generator guarantees valid JSON and keeps the
cell sources readable/diffable. Mirrors the resume-safe, GPU-auto-profiling,
Colab-safe-install pattern proven in the Detoxify / P02–P08 notebooks.
"""

from __future__ import annotations

import json
from pathlib import Path

NB = "Citation_Recommendation_Colab_Training_H100_AUTOPILOT.ipynb"


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": list(lines)}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": list(lines)}


cells = []

cells.append(md(
    "# 📚 Citation Recommendation — Colab Training (H100 AUTOPILOT, resume-safe)\n",
    "\n",
    "Fine-tunes a **context→cited-paper bi-encoder** (sentence-transformers, MNRL) on real citation\n",
    "edges, plus an optional **cross-encoder reranker** — SciLit's *prefetch→rerank* design.\n",
    "\n",
    "**How to use:** set the controls in cell 0, then **Runtime → Run all**. Everything is resume-safe\n",
    "(re-run after a disconnect and it continues from the last checkpoint). Auto-adapts H100/A100/L4/T4.\n",
))

cells.append(code(
    "#@title 0) Controls — set these, then `Runtime → Run all`  { display-mode: \"form\" }\n",
    "GIT_REPO_URL = \"https://github.com/ledinhminhquan/citerec\"  #@param {type:\"string\"}\n",
    "GIT_BRANCH   = \"main\"  #@param {type:\"string\"}\n",
    "USE_DRIVE    = True     #@param {type:\"boolean\"}\n",
    "DRIVE_SUBDIR = \"citerec\"  #@param {type:\"string\"}\n",
    "\n",
    "# --- model / data ---\n",
    "BASE_MODEL   = \"BAAI/bge-small-en-v1.5\"  #@param [\"BAAI/bge-small-en-v1.5\", \"malteos/scincl\", \"allenai/specter2_base\", \"BAAI/bge-base-en-v1.5\"]\n",
    "CITE_CONFIG  = \"cite_prediction\"  #@param [\"cite_prediction\", \"cite_prediction_new\", \"cite_prediction_aug2023refresh\"]\n",
    "MAX_TRAIN_TRIPLETS = 100000  #@param {type:\"integer\"}\n",
    "EPOCHS       = 2        #@param {type:\"integer\"}\n",
    "CORPUS_LIMIT = 50000    #@param {type:\"integer\"}\n",
    "TRAIN_RERANKER = True   #@param {type:\"boolean\"}\n",
    "RUN_AUTOPILOT  = True   #@param {type:\"boolean\"}\n",
    "HF_TOKEN     = \"\"       #@param {type:\"string\"}\n",
    "print('Controls set. Base model =', BASE_MODEL, '| cite config =', CITE_CONFIG)\n",
))

cells.append(code(
    "#@title 1) Check the GPU\n",
    "import subprocess\n",
    "print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout or 'No GPU — set Runtime→Change runtime type→GPU')\n",
))

cells.append(code(
    "#@title 2) Mount Drive + artifact paths & HF caches  (BEFORE importing torch)\n",
    "import os\n",
    "ART = '/content/artifacts'\n",
    "if USE_DRIVE:\n",
    "    try:\n",
    "        from google.colab import drive\n",
    "        drive.mount('/content/drive')\n",
    "        ART = f'/content/drive/MyDrive/{DRIVE_SUBDIR}/artifacts'\n",
    "    except Exception as e:\n",
    "        print('Drive mount skipped:', e)\n",
    "os.makedirs(ART, exist_ok=True)\n",
    "# all citerec paths derive from these env vars (resume-safe across disconnects)\n",
    "os.environ['CITEREC_ARTIFACTS_DIR'] = ART\n",
    "os.environ['HF_HOME'] = f'{ART}/hf_cache'\n",
    "os.makedirs(os.environ['HF_HOME'], exist_ok=True)\n",
    "if HF_TOKEN:\n",
    "    os.environ['HF_TOKEN'] = HF_TOKEN; os.environ['HUGGING_FACE_HUB_TOKEN'] = HF_TOKEN\n",
    "print('Artifacts ->', ART)\n",
))

cells.append(code(
    "#@title 3) Get the project source (git clone, or copy from Drive)\n",
    "import os\n",
    "os.chdir('/content')\n",
    "if os.path.isdir('/content/citerec'):\n",
    "    os.chdir('/content/citerec'); os.system('git pull')\n",
    "elif GIT_REPO_URL and 'ledinhminhquan' not in GIT_REPO_URL:\n",
    "    os.system(f'git clone -b {GIT_BRANCH} {GIT_REPO_URL} /content/citerec'); os.chdir('/content/citerec')\n",
    "else:\n",
    "    drive_src = f'/content/drive/MyDrive/{DRIVE_SUBDIR}/citerec'\n",
    "    if os.path.isdir(drive_src):\n",
    "        os.system(f'cp -r {drive_src} /content/citerec'); os.chdir('/content/citerec')\n",
    "    else:\n",
    "        raise SystemExit('Set GIT_REPO_URL to your repo, or upload the project to Drive at ' + drive_src)\n",
    "print('cwd =', os.getcwd()); print(sorted(os.listdir('.'))[:20])\n",
))

cells.append(code(
    "#@title 4) Install dependencies (Colab-safe: NEVER reinstall torch)\n",
    "# Colab ships a working CUDA torch; reinstalling it breaks the runtime. Install the\n",
    "# Colab-safe deps, then the package itself with --no-deps.\n",
    "!pip -q install -r requirements_colab.txt\n",
    "!pip -q install -e . --no-deps\n",
    "print('✓ deps installed')\n",
))

cells.append(code(
    "#@title 5) Verify environment + performance knobs (TF32)\n",
    "import torch\n",
    "print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())\n",
    "if torch.cuda.is_available():\n",
    "    torch.backends.cuda.matmul.allow_tf32 = True\n",
    "    torch.backends.cudnn.allow_tf32 = True\n",
    "    print('GPU:', torch.cuda.get_device_name(0))\n",
    "import citerec, sentence_transformers, datasets\n",
    "print('citerec', citerec.__version__, '| ST', sentence_transformers.__version__, '| datasets', datasets.__version__)\n",
))

cells.append(code(
    "#@title 6) Auto GPU profile (batch size = number of in-batch negatives)\n",
    "import torch\n",
    "name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'\n",
    "n = name.upper()\n",
    "if 'H100' in n:       BATCH, PREC, CACHED = 256, 'bf16', False\n",
    "elif 'A100' in n:     BATCH, PREC, CACHED = 128, 'bf16', False\n",
    "elif 'L4' in n:       BATCH, PREC, CACHED = 64,  'bf16', False\n",
    "elif 'T4' in n:       BATCH, PREC, CACHED = 32,  'fp16', True   # CachedMNRL recovers a big neg pool\n",
    "else:                 BATCH, PREC, CACHED = 16,  'fp16', True\n",
    "# bigger bases (scincl/specter2, ~110M) → halve the batch\n",
    "if any(k in BASE_MODEL.lower() for k in ('scincl', 'specter2', 'bge-base')): BATCH = max(8, BATCH // 2)\n",
    "BF16, FP16, TF32 = (PREC == 'bf16'), (PREC == 'fp16'), ('H100' in n or 'A100' in n)\n",
    "print(f'GPU={name} -> batch={BATCH} precision={PREC} cached_mnrl={CACHED} tf32={TF32}')\n",
))

cells.append(code(
    "#@title 7) Write the Colab training config  (configs/train_colab.yaml)\n",
    "import yaml, os\n",
    "cfg = {\n",
    "  'project_title': 'Citation Recommendation System', 'author': 'Le Dinh Minh Quan', 'student_id': '23127460',\n",
    "  'data': {'hf_corpus': 'gfissore/arxiv-abstracts-2021', 'use_hf_corpus': True, 'corpus_limit': int(CORPUS_LIMIT),\n",
    "           'cite_dataset': 'allenai/scirepeval', 'cite_config': CITE_CONFIG, 'use_hf_cite': True,\n",
    "           'max_train_triplets': int(MAX_TRAIN_TRIPLETS), 'ir_eval_dataset': 'BeIR/scidocs',\n",
    "           'synth_local_pairs': True, 'seed': 42},\n",
    "  'model': {'base_model': BASE_MODEL, 'max_seq_length': 256, 'num_train_epochs': int(EPOCHS),\n",
    "            'learning_rate': 2.0e-5, 'per_device_train_batch_size': int(BATCH), 'warmup_ratio': 0.1,\n",
    "            'mnrl_scale': 20.0, 'use_hard_negatives': True, 'cached_mnrl': bool(CACHED),\n",
    "            'bf16': bool(BF16), 'fp16': bool(FP16), 'tf32': bool(TF32), 'eval_steps': 500, 'save_steps': 500},\n",
    "  'reranker': {'model': 'cross-encoder/ms-marco-MiniLM-L6-v2', 'top_k_rerank': 100, 'enabled': True,\n",
    "               'num_train_epochs': 1, 'per_device_train_batch_size': max(16, int(BATCH)//2)},\n",
    "}\n",
    "os.makedirs('configs', exist_ok=True)\n",
    "yaml.safe_dump(cfg, open('configs/train_colab.yaml','w'), sort_keys=False)\n",
    "print(open('configs/train_colab.yaml').read())\n",
))

cells.append(code(
    "#@title 8) Build corpus + preview generated (context→cited) triplets\n",
    "!PYTHONPATH=src python -m citerec.cli --config configs/train_colab.yaml pairs --limit 4\n",
))

cells.append(md(
    "## ⭐ ONE BUTTON — autopilot (resume-safe)\n",
    "Trains the retriever (+ reranker), evaluates vs BM25/zero-shot, runs error analysis, and writes\n",
    "**report.pdf + slides.pptx + grading + a submission bundle**. Re-run to resume.\n",
))

cells.append(code(
    "#@title 9) ⭐ ONE BUTTON autopilot  (re-run to resume)\n",
    "import os\n",
    "if RUN_AUTOPILOT:\n",
    "    flag = '' if TRAIN_RERANKER else ''\n",
    "    os.system('PYTHONPATH=src python -m citerec.cli --config configs/train_colab.yaml autopilot '\n",
    "              f'--limit {int(MAX_TRAIN_TRIPLETS)}')\n",
    "else:\n",
    "    print('RUN_AUTOPILOT is off — use the individual steps below.')\n",
))

cells.append(md(
    "## Individual steps (optional) — idempotent + resume-safe\n",
))

cells.append(code(
    "#@title 10a) Train the retriever only (resumes from the last checkpoint)\n",
    "!PYTHONPATH=src python -m citerec.cli --config configs/train_colab.yaml train-retriever --limit $MAX_TRAIN_TRIPLETS --base-model \"$BASE_MODEL\"\n",
))

cells.append(code(
    "#@title 10b) Train the cross-encoder reranker (optional second stage)\n",
    "import os\n",
    "if TRAIN_RERANKER:\n",
    "    os.system('PYTHONPATH=src python -m citerec.cli --config configs/train_colab.yaml train-reranker '\n",
    "              f'--limit {int(MAX_TRAIN_TRIPLETS)}')\n",
    "else:\n",
    "    print('TRAIN_RERANKER is off.')\n",
))

cells.append(code(
    "#@title 10c) Evaluate — retriever vs BM25 + zero-shot (Recall/MRR/MAP/nDCG)\n",
    "!PYTHONPATH=src python -m citerec.cli --config configs/train_colab.yaml evaluate\n",
))

cells.append(code(
    "#@title 11) Diagnostics: eval metrics + model metadata\n",
    "import json, glob, os\n",
    "rd = os.path.join(os.environ['CITEREC_ARTIFACTS_DIR'], 'runs', 'eval', 'latest.json')\n",
    "if os.path.exists(rd):\n",
    "    print(json.dumps(json.load(open(rd)).get('summary', {}), indent=2))\n",
    "for m in glob.glob(os.path.join(os.environ['CITEREC_ARTIFACTS_DIR'], 'models', 'retriever', '*', 'model_meta.json')):\n",
    "    print(m); print(json.dumps(json.load(open(m)), indent=2)[:600])\n",
))

cells.append(md(
    "## ✅ Test the trained model\n",
))

cells.append(code(
    "#@title 12) Recommend citations with the trained model (LOCAL + GLOBAL)\n",
    "!PYTHONPATH=src python -m citerec.cli --config configs/train_colab.yaml recommend \\\n",
    "  --context \"We retrieve passages with a dual-encoder dense retriever that beats BM25 [CITATION].\" --top-k 5\n",
    "print('\\n--- GLOBAL ---')\n",
    "!PYTHONPATH=src python -m citerec.cli --config configs/train_colab.yaml recommend \\\n",
    "  --title \"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks\" \\\n",
    "  --abstract \"We combine a pretrained seq2seq model with a non-parametric dense retriever over Wikipedia.\" \\\n",
    "  --mode global --top-k 5\n",
))

cells.append(code(
    "#@title 13) Locate deliverables (report.pdf + slides.pptx + bundle)\n",
    "import glob, os\n",
    "base = os.environ['CITEREC_ARTIFACTS_DIR']\n",
    "for pat in ['submission/*/report.pdf', 'submission/*/slides.pptx', 'submission/*/submission_bundle.zip']:\n",
    "    for f in glob.glob(os.path.join(base, pat)):\n",
    "        print(round(os.path.getsize(f)/1024, 1), 'KB', f)\n",
))

cells.append(code(
    "#@title 14) (Optional) Serve the API + Gradio UI\n",
    "# !PYTHONPATH=src python -m citerec.cli --config configs/infer.yaml serve --ui --port 7860\n",
    "print('Uncomment to serve. On Colab add a tunnel (e.g. cloudflared) to expose :7860.')\n",
))

cells.append(md(
    "## ✅ Final checklist\n",
    "- [ ] GPU profile picked a sensible batch/precision for your card\n",
    "- [ ] `train-retriever` finished and wrote `models/retriever/<version>/`\n",
    "- [ ] (optional) `train-reranker` wrote `models/reranker/<version>/`\n",
    "- [ ] `evaluate` shows the fine-tuned retriever beating BM25 / zero-shot on Recall@10 / MRR\n",
    "- [ ] `report.pdf` + `slides.pptx` + `submission_bundle.zip` exist under `artifacts/submission/`\n",
    "- [ ] Everything persisted to Drive (so a disconnect resumes cleanly)\n",
))


def main():
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out = Path(__file__).resolve().parent / NB
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    # validate
    json.loads(out.read_text(encoding="utf-8"))
    print(f"wrote {out}  ({len(cells)} cells)")


if __name__ == "__main__":
    main()
