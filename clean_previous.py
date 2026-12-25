"""Preview or delete failed benchmark retry archives. Current phases are never selected."""
import argparse
from pathlib import Path
import re
import shutil

import report

ARCHIVE = re.compile(r"(speed|modules|operators)\.previous_[0-9]{8}_[0-9]{6}_[0-9]{6}")
FAILURE = re.compile(r"ChildFailedError|OutOfMemoryError|CUDA out of memory|SIGKILL|"
                     r"exitcode\s*:\s*-?[1-9]\d*|^\s*(?:\[rank\d+\]:\s*)?(?:[\w.]+Error|[\w.]+Exception):",
                     re.I | re.M)


def failed(path):
    log = path / "run.log"
    if not log.is_file() or log.is_symlink():
        return False
    # The current summary overwrites old status. Preserve even partial results
    # with a performance record or a completed collection step.
    if (path / "segments.csv").exists() or any(path.rglob("*.performance.json")):
        return False
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 512 * 1024))
        return bool(FAILURE.search(stream.read().decode("utf-8", errors="replace")))


def clean(root, delete=False):
    root = root.resolve()
    cases, _, _, _ = report.load_run(root)
    count = kept = size = 0
    for case in cases:
        folder = root / case.label
        if not folder.is_dir() or folder.is_symlink() or folder.resolve().parent != root or folder.is_mount():
            continue
        for path in sorted(folder.iterdir()):
            if not ARCHIVE.fullmatch(path.name) or not path.is_dir():
                continue
            if (path.is_symlink() or path.resolve().parent != folder or path.is_mount()
                    or not failed(path)):
                kept += 1
                continue
            total = 0
            for item in path.rglob("*"):
                if item.is_symlink() or item.is_mount():
                    break
                if item.is_file():
                    total += item.stat().st_size
            else:
                print("DELETE" if delete else "PREVIEW", path, f"{total / 2**20:.1f} MiB", flush=True)
                if delete:
                    shutil.rmtree(path)
                size += total
                count += 1
                continue
            kept += 1
    print(f"{count} {'deleted' if delete else 'candidates'}, {size / 2**30:.2f} GiB, {kept} preserved")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--delete", action="store_true", help="permanently remove the listed failed archives")
    args = parser.parse_args()
    try:
        clean(args.root, args.delete)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
