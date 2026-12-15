"""Kaggle GPU job: baseline S3 (MedCPT cross-encoder + criteria) for 2022 and 2023.

Runs the repo's own `python -m src.rerank.rerank` with exactly the arguments of
scripts/finish_study.sh, on a bundle holding src/, topics/qrels, the hybrid runs and
SQLite files reduced to the top-100 trials per topic (the only trials rerank reads;
local check: doc_texts identical to the full DB on 200 sampled trials per year).
Outputs /kaggle/working/rerank_medcpt_crit.{test,2023}.txt and logs.
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==5.16.1", "pytrec-eval-terrier==0.5.10"], check=True)
import torch  # noqa: E402

assert torch.cuda.is_available(), "GPU not available"
repo = "/tmp/repo"
tars = glob.glob("/kaggle/input/**/bundle.tar.gz", recursive=True)
if tars:
    os.makedirs(repo, exist_ok=True)
    with tarfile.open(tars[0]) as t:
        t.extractall(repo, filter="data")
else:  # Kaggle unpacks uploaded archives into the dataset directory
    found = glob.glob("/kaggle/input/**/src/rerank/rerank.py", recursive=True)
    assert len(found) == 1, found
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(found[0]))), repo)
print("bundle:", sorted(os.listdir(repo)), flush=True)

for year, split in (("2022", "test"), ("2023", "2023")):
    out = f"/kaggle/working/rerank_medcpt_crit.{split}.txt"
    cmd = [sys.executable, "-m", "src.rerank.rerank", "--run", f"runs/hybrid.{split}.txt",
           "--model", "medcpt", "--year", year, "--device", "cuda", "--with-criteria",
           "--db", f"data/mini.{split}.db", "--out", out]
    print(" ".join(cmd), flush=True)
    with open(f"/kaggle/working/rerank.{split}.log", "w") as log:
        p = subprocess.run(cmd, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, env={**os.environ, "PYTHONPATH": repo})
        log.write(p.stdout)
    print(p.stdout[-3000:], flush=True)
    p.check_returncode()
