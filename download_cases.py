"""Download selected benchmark cases over SSH to a local ZIP."""
import argparse
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import time
from zipfile import ZipFile, BadZipFile


# Reuse the server's existing case numbering and previous-directory filters.
REMOTE = """
import os, sys
from pathlib import Path
from zipfile import ZipFile
output = sys.stdout.buffer
sys.stdout = sys.stderr
repo, root, mode, *ids = sys.argv[1:]
sys.path.insert(0, os.path.abspath(repo))
from find_cases import locate, files
paths = locate(Path(root), map(int, ids))
entries = []
for number, folder in paths.items():
    selected = [p for p in files(folder) if mode == 'cases' or p.suffix.lower() == '.mp4']
    if not selected:
        raise ValueError(f'No {mode} files for Case {number}')
    for path in selected:
        entries.append((path, f'{number}_{folder.name}/{path.relative_to(folder).as_posix()}'))
print(f'{len(entries)} files, {sum(p.stat().st_size for p, _ in entries)/2**30:.2f} GiB', flush=True)
# Some pipes expose an unreliable tell(). Let zipfile count bytes itself.
class Pipe:
    def write(self, data):
        return output.write(data)
    def flush(self):
        output.flush()

with ZipFile(Pipe(), 'w', strict_timestamps=False) as archive:
    for path, name in entries:
        archive.write(path, name)
"""


def download(args):
    ids = list(dict.fromkeys(map(str, args.ids)))
    mode = "videos" if args.videos else "cases"
    repo = args.repo or str(PurePosixPath(args.root).parent.parent)
    cmd = ["ssh", "-T"]
    if args.port:
        cmd += ["-p", str(args.port)]
    cmd += ["--", args.host, shlex.join(["python3", "-", repo, args.root, mode, *ids])]
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / (mode + "_" + "_".join(ids) + ".zip")
    print(target.resolve(), flush=True)
    stream = target.open("xb")
    try:
        with stream, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                proc.stdin.write(REMOTE.encode())
                proc.stdin.close()
                last = time.monotonic()
                while chunk := proc.stdout.read(1024 * 1024):
                    stream.write(chunk)
                    if time.monotonic() - last >= 2:
                        print(f"Downloaded {stream.tell()/2**20:.1f} MiB", flush=True)
                        last = time.monotonic()
                if proc.wait():
                    raise RuntimeError(f"SSH or remote script failed ({proc.returncode})")
            except BaseException:
                proc.kill()
                raise
        with ZipFile(target) as archive:
            if not archive.infolist():
                raise ValueError("Empty archive")
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    print(f"Saved {target.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="user@server or SSH alias")
    parser.add_argument("root", help="remote results path, e.g. /data/Hy-Nomas/output/int8")
    parser.add_argument("ids", type=int, nargs="+")
    parser.add_argument("-o", "--out", required=True, type=Path, help="local directory")
    parser.add_argument("-p", "--port", type=int)
    parser.add_argument("--repo", help="remote repo, defaults to two levels above root")
    parser.add_argument("--videos", action="store_true", help="download only MP4 files")
    args = parser.parse_args()
    try:
        download(args)
    except (OSError, RuntimeError, BadZipFile, ValueError) as exc:
        parser.error(str(exc))
