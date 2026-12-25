"""Locate benchmark cases by report ID and optionally bundle their current outputs."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import report


def locate(root, ids):
    cases, numbers, _, _ = report.load_run(root)
    paths = {}
    for number in dict.fromkeys(ids):
        matches = [root / c.label for c in cases if numbers.get(c.label) == number]
        if len(matches) != 1 or not matches[0].is_dir():
            raise ValueError(f"Case {number}: no unique existing directory under {root}")
        path = matches[0]
        if path.is_symlink() or path.resolve().parent != root.resolve():
            raise ValueError(f"Unsafe case path: {path}")
        paths[number] = path
        print(f"{number}: {path.resolve()}")
    return paths


def files(folder):
    for entry in sorted(folder.iterdir()):
        if entry.is_symlink() or entry.is_mount() or ".previous_" in entry.name:
            continue
        if entry.is_dir():
            yield from files(entry)
        elif entry.is_file():
            yield entry


def bundle(root, paths, videos=False):
    prefix = "videos" if videos else "cases"
    target = root / (prefix + "_" + "_".join(map(str, paths)) + ".zip")
    entries = []
    for number, folder in paths.items():
        selected = [p for p in files(folder) if not videos or p.suffix.lower() == ".mp4"]
        if not selected:
            raise ValueError(f"Case {number}: no {'MP4' if videos else 'output'} files")
        for path in selected:
            entries.append((path, f"{number}_{folder.name}/{path.relative_to(folder).as_posix()}"))
    print(f"{len(entries)} files, {sum(p.stat().st_size for p, _ in entries)/2**30:.2f} GiB", flush=True)
    with target.open("xb") as stream:
        try:
            with ZipFile(stream, "w", compression=ZIP_STORED, strict_timestamps=False) as archive:
                for path, name in entries:
                    archive.write(path, name)
        except BaseException:
            stream.close()
            target.unlink()
            raise
    print(target.resolve())
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("ids", type=int, nargs="+")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pack", action="store_true", help="ZIP current case folders including traces")
    group.add_argument("--videos", action="store_true", help="ZIP only current MP4 files")
    args = parser.parse_args()
    try:
        paths = locate(args.root, args.ids)
        if args.pack or args.videos:
            bundle(args.root, paths, args.videos)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
