"""Optional BenchSeq CPU delivery timestamps. Retain only final uint8 pixels."""

from collections import Counter
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
from time import perf_counter, sleep, time

import numpy as np

from hymm.utils.video_output import video_to_uint8_numpy


@contextmanager
def capture_window(rank, world, gate, nvtx, note, timeout=120):
    """Park peers on the CPU across both edges of the node-wide CUDA trace.

    The old final NCCL barrier let nonzero ranks enqueue all_gather_object
    while rank 0 was still inside range_pop. A second NCCL barrier there
    would introduce the very same dependency. Use fresh local files instead.
    """

    def wait_for(paths):
        deadline = perf_counter() + timeout
        while True:
            if (gate / "aborted").exists():
                raise RuntimeError("A peer aborted NSYS capture")
            missing = [p.name for p in paths if not p.exists()]
            if not missing:
                return
            if perf_counter() >= deadline:
                raise TimeoutError(f"NSYS CPU rendezvous timed out waiting for {missing}")
            sleep(0.02)

    def arrive(state):
        note(state)
        (gate / f"{state}.{rank}").touch()
        if rank == 0:
            wait_for([gate / f"{state}.{i}" for i in range(world)])

    try:
        arrive("ready")
        if rank == 0:
            note("opening")
        with nvtx.range("seq_capture") if rank == 0 else nullcontext():
            if rank == 0:
                (gate / "open").touch()
            else:
                wait_for([gate / "open"])
            note("capturing")
            yield
            # The inner InferenceMetrics.__exit__ already synchronized this GPU.
            arrive("drained")
            if rank == 0:
                note("closing")
        if rank == 0:
            (gate / "closed").touch()
        else:
            wait_for([gate / "closed"])
        note("released")
    except BaseException:
        (gate / "aborted").touch()
        note("failed")
        raise


@contextmanager
def system_timeline(rank):
    """Local NVTX annotations. No new CUDA collectives for tracing."""
    import torch
    from hymm.utils.inference_metrics import observe_stages

    directory = os.getenv("HY_SEQ_TRACE_DIR")
    gate = os.getenv("HY_SEQ_GATE_DIR")
    counts = Counter()

    def note(stage):
        if directory:
            counts[stage] += 1
            with (Path(directory) / f"rank{rank}.jsonl").open("a", encoding="utf-8") as log:
                print(
                    json.dumps(dict(ts=time(), stage=stage, count=counts[stage], pid=os.getpid())), file=log
                )

    class Markers:
        @staticmethod
        def stage(name):
            if name in ("denoise", "cache_write", "vae_total", "vae_stream_preview", "output_to_cpu"):
                note(name)
            return torch.cuda.nvtx.range(name)

    window = nullcontext()
    if gate:
        world = torch.distributed.get_world_size()
        torch.cuda.synchronize()
        window = capture_window(rank, world, Path(gate), torch.cuda.nvtx, note)
    with window, torch.cuda.nvtx.range(f"seq_rank_{rank}"), observe_stages(Markers()):
        yield


class Handoff:
    def __init__(self, start, frames, chunk):
        self.start, self.frames, self.chunk = start, frames, chunk
        self.events = []
        self.previews = []
        self.buffer = self.error = None
        self.sent = 0

    def callback(self, segment, count, prefix, stable):
        # The pipeline catches callback exceptions. Propagate them at finish().
        try:
            self.previews.append([perf_counter() - self.start, int(prefix.shape[2])])
            # EOS finalizes the remaining tail. Earlier previews may be replaced.
            end = prefix.shape[2] if segment + 1 == count else min(prefix.shape[2], stable)
            if not self.sent <= end <= self.frames:
                raise ValueError("Invalid cumulative frame count")
            if end > self.sent:
                block = video_to_uint8_numpy(prefix[0, :, self.sent : end], self.chunk)
                if self.buffer is None:
                    self.buffer = np.empty((self.frames, *block.shape[1:]), dtype=block.dtype)
                self.buffer[self.sent : end] = block
                self.sent = end
            self.events.append([perf_counter() - self.start, end, int(segment)])
        except Exception as exc:
            self.error = exc
            raise

    def finish(self, video):
        if self.error:
            raise self.error
        if self.events:
            if self.sent != self.frames or video.shape[1] != self.sent:
                raise ValueError("Incomplete streaming callback")
            return self.buffer
        output = video_to_uint8_numpy(video, self.chunk)
        self.events.append([perf_counter() - self.start, len(output), -1])
        return output


class LinearShapes:
    """Count local matrix dimensions without retaining tensors or synchronizing CUDA."""

    def __init__(self, pipeline):
        self.counts = Counter()
        self.handles = []
        self.skipped = []
        for part, root in (("DiT", pipeline.transformer), ("VAE", pipeline.vae)):
            if part == "VAE" and getattr(pipeline.args.vae, "compile_decoder", False):
                self.skipped.append(part)
                continue
            for module in root.modules():
                name = type(module).__name__
                if name not in ("Int8StoredBF16Linear", "Linear", "TritonFP8Linear", "FP8Linear"):
                    continue
                if name == "Int8StoredBF16Linear":
                    mode = "W8A8" if module.use_w8a8 else "W8A16"
                    weight = module.weight_q
                elif name == "Linear":
                    mode, weight = "float", module.weight
                else:
                    mode, weight = "FP8", module.fp8_weight
                n, k = weight.shape

                def record(layer, inputs, key=(part, mode, n, k, weight.element_size())):
                    if inputs:
                        x = inputs[0]
                        self.counts[key + (x.numel() // key[3], x.element_size())] += 1

                self.handles.append(module.register_forward_pre_hook(record))

    def save(self, directory, rank):
        for handle in self.handles:
            handle.remove()
        data = [
            dict(part=p, mode=mode, n=n, k=k, weight_bytes=w, m=m, input_bytes=x, calls=count)
            for (p, mode, n, k, w, m, x), count in self.counts.items()
        ]
        (directory / f"shapes.rank{rank}.json").write_text(
            json.dumps(dict(skipped=self.skipped, shapes=data)), encoding="utf-8"
        )
