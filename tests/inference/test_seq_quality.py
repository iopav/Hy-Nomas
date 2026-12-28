import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from bench2 import write_csv
from benchseq import SequenceCase
from seq_quality import compare, psnr, render, select, ssim


def test_metrics():
    a = np.zeros((32, 32, 3), np.uint8)
    b = a + 10
    assert math.isinf(psnr(0))
    assert psnr(100) == pytest.approx(28.1308036)
    assert ssim(a, a) == pytest.approx(1)
    assert ssim(a, b) == pytest.approx(2.55**2 / (100 + 2.55**2))


def clip(path, values, rate=24):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), rate, (832, 480))
    assert writer.isOpened()
    for v in values:
        writer.write(np.full((480, 832, 3), v, np.uint8))
    writer.release()


def test_quality(tmp_path):
    (tmp_path / "benchseq.json").write_text('{"suite":"all","fp8_backend":"triton"}')
    cases = list(SequenceCase.catalog(backend="triton"))
    rows = [dict(case=c.label, phase="speed", status="failed" if i == 16 else "ok",
                 generated_fps=i, frames=3, playback_fps=24) for i, c in enumerate(cases, 1)]
    write_csv(tmp_path / "summary.csv", rows)
    for n in (7, 8, 15):
        clip(tmp_path / cases[n-1].label / "speed/sample.mp4", [40, 90, 80])
    selected = list(select(tmp_path, (None, None)))
    assert [item["num"] for item in selected] == [8, 15]
    assert next(select(tmp_path, (7, 15)))["num"] == 7
    with pytest.raises(ValueError):
        list(select(tmp_path, (9, 8)))
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    clip(a, [40, 90, 80])
    clip(b, [40, 50, 80])
    short, long = compare(selected[0], a), compare(selected[1], b)
    assert short["ssim"] == pytest.approx(1) and math.isinf(short["psnr"])
    assert long["worst"] == 1 and long["mae"] > 0
    page = render([short, long])
    assert page.count("data:image/jpeg") == 6 and "LONG · #15" in page
    clip(b, [40, 50])
    with pytest.raises(ValueError, match="长度不同"):
        compare(selected[1], b)
    clip(b, [40, 50, 80], 25)
    with pytest.raises(ValueError, match="播放帧率"):
        compare(selected[1], b)
