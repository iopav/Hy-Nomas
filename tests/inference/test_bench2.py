import csv
import json
from pathlib import Path
import subprocess

import pytest

import bench2


def test_comparisons():
    cases = bench2.matrix("all", 0)
    assert len(cases) == len({c.label for c in cases}) == 40
    assert list(cases)[18] == bench2.Case(480, 832, 0)
    assert [c.tile for c in list(cases)[36:]] == [512, 256, 512, 256]
    for h, w in [(720, 1280), (480, 832)]:
        def group(name):
            return {c for c, groups in cases.items() if name in groups and (c.height, c.width) == (h, w)}
        assert group("stream") == {bench2.Case(h, w, 0, stream=s) for s in (False, True)}
        assert len(group("offload")) == 12
        assert {(c.sp, c.tp) for c in group("tp")} == {(2, 1), (4, 1), (8, 1), (1, 2), (1, 4), (1, 8)}
        assert all(c.text_cpu and c.vae_cpu and c.dit_cpu == "decode" for c in group("tp"))
    assert {c.tile for c in bench2.matrix("tile", 0)} == {0, 256, 512}


@pytest.mark.parametrize("args", [["--tile", "64"], ["--overlap", "19"], ["--tile", "-32"],
                                  ["--", "inference.rollout_type=chunk_ar"],
                                  ["--", "++inference.sparse_attention.enabled=true"]])
def test_invalid(args):
    with pytest.raises(SystemExit) as err:
        bench2.main(["--dry-run", *args])
    assert err.value.code == 2


def test_grid(tmp_path, monkeypatch):
    root = tmp_path / "results"
    config = tmp_path / "test.yaml"
    config.write_text("name: test")
    source = tmp_path / "command.json"
    source.write_text(json.dumps({"argv": ["bash", "scripts/inference/inference_from_config.sh",
                                           str(config), "dit_weight=/d/a_b", "inference.seed=33",
                                           "inference.rollout_type=chunk_ar"]}))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,6,5,4,3,2,1,0")

    def launch(cmd, env, stdout, **kwargs):
        opts = dict(s.split("=", 1) for s in cmd if "=" in s)
        assert opts["inference.rollout_type"] == "seg_ar"
        assert opts["dit_weight"] == "/d/a_b" and opts["inference.seed"] == "33"
        assert opts["inference.sparse_attention.enabled"] == opts["inference.sparse_optim.enabled"] == "false"
        assert opts["inference.seg_ar_segment_vae_decode"] == opts["model.vae.stable_prefix_streaming"]
        assert opts["parallelism.dit_cpu_offload"] == "false" or opts["parallelism.dit_cpu_offload_for_decode"] == "false"
        world = int(cmd[4]) * int(cmd[6])
        assert env["CUDA_VISIBLE_DEVICES"].split(",") == list("76543210")[:world]
        if world == 2:
            raise subprocess.CalledProcessError(1, cmd)
        stdout.write("First decoded frame available after: 30.00s\nFirst decoded frame available after: 2.50s\n")
        h, w = json.loads(opts["inference.video_size"])
        data = dict(rollout="seg_ar", height=h, width=w, steps=8, seed=33, num_frames=4,
                    input_boundaries=[0, 4], prompt_sha256="a", video_fps=24, generated_fps=2,
                    total_seconds=2, peak_allocated_gib=10,
                    ranks=[dict(rank=i, sparse_calls=0, ar_chunk_ms=[3]) for i in range(world)],
                    chunks=[dict(segment=0, segment_latents=1, chunk_latents=1, tokens_per_latent=390,
                                 video_tokens=390, q_slots=391, kv_slots=391)])
        (Path(opts["inference.save_path"]) / "a.performance.json").write_text(json.dumps(data))

    monkeypatch.setattr(subprocess, "run", launch)
    assert bench2.main(["--speed-only", "--output", str(root), "--from-run", str(source)]) == 1
    with (root / "fps.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 40 and sum(r["status"] == "failed" for r in rows) == 4
    assert [r["first_frame_ar_s"] for r in rows if r["stream"] == "True"] == ["2.5", "2.5"]
    # Old directories have no manifest. Recover their inputs and only retry failed jobs.
    (root / "bench2.json").unlink()
    attempts = []
    def retry(cmd, **kwargs):
        attempts.append(cmd)
        launch(cmd, **kwargs)
    monkeypatch.setattr(subprocess, "run", retry)
    assert bench2.main(["--resume", str(root), "--speed-only"]) == 1
    assert len(attempts) == 4


def test_resume_each_pass(tmp_path, monkeypatch):
    root = tmp_path / "results"
    config = tmp_path / "preset.yaml"
    config.write_text("name: test")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []

    def launch(cmd, env, **kwargs):
        calls.append(env["HY_GRID_PASS"])
        if calls == ["speed", "modules"]:
            raise subprocess.CalledProcessError(1, cmd)

    def collect(path, phase, rollout, sparse, world):
        files = ["a.performance.json", "chunks.csv", "segments.csv"]
        if phase == "modules":
            files += ["rank_stages.csv", "rank_timings.md"]
        if phase == "operators":
            files.append("communication.csv")
            for r in range(world):
                files += [f"sample.rank{r}.cpu_self.txt", f"sample.rank{r}.cuda_self.txt",
                          f"sample.rank{r}.chrome_trace.json.gz", f"traffic.rank{r}.json"]
        for name in files:
            (path / name).write_text("test")
        return dict(prompt_sha256="a", seed=42, steps=8, frames=4, playback_fps=24,
                    segment_latents="[1]", chunk_latents="[1]", actual_hw="480x832")

    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.setattr(bench2, "collect", collect)
    assert bench2.main(["--case", "19", "--config", str(config), "--output", str(root)]) == 1
    assert calls == ["speed", "modules", "operators"]
    resume = ["--resume", str(root)]
    calls.clear()
    assert bench2.main(resume) == 0
    assert calls == ["modules"]
    assert len(list(root.glob("*/modules.previous_*/run.log"))) == 1
    calls.clear()
    assert bench2.main(resume) == 0 and not calls
    next(root.glob("*/operators/sample.rank7.cuda_self.txt")).unlink()
    assert bench2.main(resume + ["--dry-run"]) == 0 and not calls
    assert bench2.main(resume) == 0 and calls == ["operators"]
    with (root / "summary.csv").open(encoding="utf-8-sig") as stream:
        assert [r["status"] for r in csv.DictReader(stream)] == ["ok"] * 3
    with pytest.raises(SystemExit):
        bench2.main(resume + ["--seed", "123"])
    config.write_text("name: changed")
    with pytest.raises(SystemExit):
        bench2.main(resume)
