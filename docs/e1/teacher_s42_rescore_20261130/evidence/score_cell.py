import csv, os, shlex, shutil, subprocess
from datetime import datetime, timezone
from pathlib import Path
CELL = In[-1]   # mã của chính ô này
REPO, RUNS = Path("/content/vi-dfd"), Path(DRIVE_ROOT) / "runs"
LOCAL = REPO / "results/runs"
assert not list(RUNS.glob("*_teacher_s42_*")), "Drive đã có run teacher, kiểm tra trước khi chấm thêm"
ENV = {**os.environ, "PYTHONPATH": str(Path.home() / ".cache/vi-dfd/parseq"), "DFD_PLATFORM": "colab"}
before = set(os.listdir(LOCAL)) if LOCAL.exists() else set()
cmd = [PY, "eval.py", "--config", "configs/runs/E1/teacher_s42.yaml",
       "--checkpoint", str(TEACHER), "--data-root", str(DATA / "lmdb"),
       "--subset-dir", str(DATA / "splits" / "subsets"),
       "--splits", "validation", "test", "unseen_test", "--device", "cuda"]
p = subprocess.run(cmd, cwd=REPO, env=ENV, capture_output=True, text=True)
print(p.stdout[-3000:], p.stderr[-3000:])
assert p.returncode == 0, "eval.py lỗi"
(new,) = set(os.listdir(LOCAL)) - before

def out(*args):
    return subprocess.run(args, capture_output=True, text=True).stdout

evidence = LOCAL / new / "evidence"
evidence.mkdir()
logs = {
    "score_cell.py": CELL,
    "eval.log": f"$ {shlex.join(cmd)}\nexit {p.returncode}\n\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}",
    "check_data.log": check.stdout + check.stderr,
    "pytest.log": test.stdout + test.stderr,
    "session.txt": (f"utc {datetime.now(timezone.utc).isoformat()}\n"
                    + out("git", "-C", str(REPO), "log", "-1", "--format=commit %H%d")
                    + "git status: " + (out("git", "-C", str(REPO), "status", "--porcelain") or "clean\n")
                    + out("nvidia-smi")),
}
for name, text in logs.items():
    (evidence / name).write_text(text, encoding="utf-8")
shutil.copytree(LOCAL / new, RUNS / new)
for r in csv.DictReader(open(RUNS / new / "metrics.csv", encoding="utf-8")):
    print(r["split"], r["subset"], r["num_words"], r["word_acc"], "tone_er", r["tone_er"])
print("->", RUNS / new)