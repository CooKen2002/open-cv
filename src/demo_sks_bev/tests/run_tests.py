"""
Chạy toàn bộ test, không cần cửa sổ hay camera:
    python src/demo_sks_bev/tests/run_tests.py            # tất cả
    python src/demo_sks_bev/tests/run_tests.py detect     # chỉ test có chữ "detect" trong tên
"""
import contextlib
import importlib
import io
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
MODULES = ("test_units", "test_detect", "test_pipeline")


def load(module):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    importlib.import_module("synth")
    return importlib.import_module(module)


def run_one(module, name):
    import cv2
    cv2.setNumThreads(2)
    out, t = io.StringIO(), time.perf_counter()
    try:
        with contextlib.redirect_stdout(out):
            getattr(load(module), name)()
        return module, name, True, out.getvalue(), time.perf_counter() - t
    except Exception:
        return module, name, False, out.getvalue() + traceback.format_exc(), time.perf_counter() - t


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    key = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = [(m, n) for m in MODULES for n in dir(load(m)) if n.startswith("test_") and key in f"{m}.{n}"]
    failed = 0
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        for f in as_completed([pool.submit(run_one, *job) for job in jobs]):
            module, name, ok, out, dt = f.result()
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'} {module}.{name} ({dt:.1f}s)")
            notes = out if not ok else "\n".join(line for line in out.splitlines() if line.startswith("  ") and "nền thật" in line or "không điểm nào sai" in line)
            if notes:
                print(notes)
    print(f"{len(jobs) - failed}/{len(jobs)} đạt")
    sys.exit(1 if failed else 0)
