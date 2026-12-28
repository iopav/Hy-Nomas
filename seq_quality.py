"""Offline 480p comparison of two BenchSeq speed videos against matched references."""
import argparse
import base64
import json
import math
from html import escape
from pathlib import Path

import cv2
import numpy as np

from report import load_run


def select(root, ids):
    cases, numbers, records, warnings = load_run(root)
    for warning in warnings:
        print(warning)
    for seq, desired in zip(("short", "long"), ids):
        choices = []
        for case in cases:
            if getattr(case, "sequence", None) != seq or case.label not in numbers:
                continue
            num = numbers[case.label]
            if desired is not None and desired != num:
                continue
            row = records.get((case.label, "speed"), {})
            if row.get("status") != "ok":
                continue
            fps = float(row.get("generated_fps") or 0)
            if math.isfinite(fps) and fps > 0:
                choices.append((fps, num, case, row))
        if not choices:
            raise ValueError(f"{seq} 没有匹配的成功测速记录，请检查组号及 {root}/summary.csv")
        fps, num, case, row = max(choices, key=lambda x: x[0])
        folder = root / case.label / "speed"
        videos = [p for p in folder.glob("*.mp4") if not p.stem.endswith("_keys")]
        if len(videos) != 1:
            raise ValueError(f"#{num} 在 {folder} 找到 {len(videos)} 个 MP4，需要唯一的测速视频")
        mode = "W8A16" if case.compute == "none" else "W8A8"
        config = f'{"Sparse" if case.sparse else "Dense"} · KV {case.kv_precision.upper()} · {mode}'
        yield dict(seq=seq, num=num, fps=fps, config=config, video=videos[0], row=row, vae=case.vae_format,
                   selection="指定组号" if desired else f"{len(choices)}/8 组有效测速中最快")


def ssim(a, b):
    """Local SSIM on 8-bit grayscale, valid Gaussian windows."""
    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]

    x, y = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float64) for im in (a, b))
    u, v = blur(x), blur(y)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    brightness = (2*u*v + c1) / (u*u + v*v + c1)
    structure = (2*(blur(x*y) - u*v) + c2) / (blur(x*x + y*y) - u*u - v*v + c2)
    return float(np.mean(brightness * structure))


def psnr(mse):
    return 10 * math.log10(255**2 / mse) if mse else math.inf


def jpeg(frame):
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("预览图编码失败")
    return base64.b64encode(buf).decode("ascii")


def compare(item, baseline):
    video, row = item["video"], item["row"]
    if not baseline.is_file() or baseline.samefile(video):
        raise ValueError(f"baseline 不存在或与测速视频为同一文件 {baseline}")
    left, right = cv2.VideoCapture(str(baseline)), cv2.VideoCapture(str(video))
    metrics, worst = [], -1
    try:
        if not left.isOpened() or not right.isOpened():
            raise ValueError(f"无法解码 {baseline} 或 {video}")
        rates = [cap.get(cv2.CAP_PROP_FPS) for cap in (left, right)]
        if row.get("playback_fps"):
            rates.append(float(row["playback_fps"]))
        if not all(math.isfinite(f) and f > 0 for f in rates) or max(rates)-min(rates) > 0.001:
            raise ValueError(f"播放帧率无效或不一致 {rates}")
        counts = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in (left, right)]
        if row.get("frames"):
            counts.append(int(row["frames"]))
        while True:
            ok1, a = left.read()
            ok2, b = right.read()
            if not ok1 and not ok2:
                break
            if not ok1 or not ok2:
                raise ValueError(f"第 {len(metrics)+1} 帧起两段视频长度不同或解码失败")
            if a.shape != b.shape or a.shape[:2] != (480, 832):
                raise ValueError(f"需要 480×832，实际为 {a.shape} 和 {b.shape}")
            diff = cv2.absdiff(a, b)
            mse = float(np.mean(np.square(diff, dtype=np.float32), dtype=np.float64))
            metrics.append((mse, ssim(a, b), float(diff.mean())))
            if worst < 0 or mse > metrics[worst][0]:
                worst = len(metrics)-1
                preview = a, b, cv2.convertScaleAbs(diff, alpha=5)
        if not metrics or any(n > 0 and n != len(metrics) for n in counts):
            raise ValueError(f"帧数不符，实际解码 {len(metrics)}，元数据 {counts}")
    finally:
        left.release()
        right.release()
    mse, similarity, mae = np.mean(metrics, axis=0)
    return dict(item, baseline=baseline, rate=rates[0], metrics=metrics, worst=worst,
                psnr=psnr(mse), ssim=similarity, mae=mae, images=list(map(jpeg, preview)))


def db(x):
    return f"{x:.2f}" if math.isfinite(x) else "∞"


def section(r):
    worst, data = r["worst"], r["metrics"]
    samples = [[db(psnr(m)), round(s, 5), round(e, 3)] for m, s, e in data]
    pictures = "".join(f'<figure><img src="data:image/jpeg;base64,{img}"><figcaption>{label}</figcaption></figure>'
                       for img, label in zip(r["images"], ("Baseline", f'BenchSeq #{r["num"]}', "绝对差值 · 放大 5 倍")))
    return f"""<section><h2>{r['seq'].upper()}　#{r['num']} · {r['config']}</h2>
    <p>{r['selection']}　·　播放 {r['rate']:g} FPS　·　{len(data)} 帧　·　VAE {escape(r['vae'])} · 卸载关</p>
    <p>Baseline　{escape(str(r['baseline']))}<br>BenchSeq　{escape(str(r['video']))}</p>
    <h3>PSNR 最低帧　#{worst+1}　·　{samples[worst][0]} dB　·　SSIM {samples[worst][1]:.5f}</h3>
    <div class="pictures">{pictures}</div>
    <h3>逐帧 SSIM　·　拖动滑块查看数值</h3>
    <canvas width="1200" height="140"></canvas>
    <input type="range" aria-label="帧号" min="1" max="{len(data)}" value="{worst+1}">
    <output></output><script type="application/json">{json.dumps(samples)}</script></section>"""


def render(results):
    rows = "".join(f"""<tr><th>{r['seq'].upper()} · #{r['num']}</th><td>{r['config']}</td>
        <td>{r['fps']:.2f}</td><td>{len(r['metrics'])}</td><td><b>{db(r['psnr'])}</b></td>
        <td><b>{r['ssim']:.5f}</b></td><td>{r['mae']:.3f}</td>
        <td>{db(psnr(r['metrics'][r['worst']][0]))} · #{r['worst']+1}</td></tr>""" for r in results)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BenchSeq · 480p 视频对照</title><style>
body{max-width:1260px;margin:3vw auto;padding:0 2vw;background:#f3f6f8;color:#162f46;font:15px/1.6 system-ui;font-variant-numeric:tabular-nums}
section,.summary{background:white;border:1px solid #dae2e8;border-radius:14px;margin:20px 0;padding:20px}
h1,h2,h3,p{margin:0 0 12px}p,figcaption{color:#506578;overflow-wrap:anywhere}h3{font-size:16px;margin-top:18px}
table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right}th,td{padding:12px;border-bottom:1px solid #dae2e8}
thead{background:#18354d;color:white}th:first-child{text-align:left}b,output{color:#00685d;font-weight:700}
.pictures{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}figure{margin:0}img,input,canvas{width:100%;accent-color:#007e70}
canvas{background:#f4f8fa}output{display:block} @media(max-width:700px){.pictures{grid-template-columns:1fr}}
</style><body><h1>BenchSeq · 480p 视频对照</h1>
<p>480 × 832　·　两组分别与同输入的 baseline 逐帧比较。生成 FPS 来自 speed 轮，不能用不同输入的分数判断哪个配置更好。</p>
<div class="summary" style="overflow:auto"><table><thead><tr><th>输入 · 组号</th><th>配置</th><th>生成 FPS</th><th>帧数</th>
<th>PSNR ↑ dB</th><th>SSIM ↑</th><th>MAE ↓</th><th>最低 dB · 帧号</th></tr></thead><tbody>""" + rows + """
</tbody></table></div><p>按解码顺序从第 1 帧配对，不缩放、不截断。PSNR 由全片 RGB 均方误差计算，峰值 255，完全一致显示 ∞。
MAE 为 RGB 平均绝对误差。SSIM 取灰度图 11×11 高斯窗口（σ=1.5）有效区域均值，再逐帧平均。预览图的 JPEG 压缩不参与计算。
分数反映编码后与参考视频的相似度，需另行确认提示词、种子和起始时间一致。</p>""" + "".join(map(section, results)) + """
<script>
for(const box of document.querySelectorAll('section')){
 const data=JSON.parse(box.querySelector('script').textContent), slider=box.querySelector('input');
 const ctx=box.querySelector('canvas').getContext('2d'), n=data.length;
 const lo=data.reduce((a,v)=>Math.min(a,v[1]),1), low=Math.min(.99,Math.floor(lo*100)/100);
 const x=i=>70+1110*i/Math.max(n-1,1), y=s=>14+110*(1-s)/(1-low);
 function draw(){
  const i=slider.value-1, [db,s,e]=data[i];
  box.querySelector('output').textContent='第 '+(i+1)+' 帧　 PSNR '+db+' dB　 SSIM '+s.toFixed(5)+'　 MAE '+e.toFixed(3);
  ctx.clearRect(0,0,1200,140);ctx.font='16px system-ui';ctx.fillStyle='#345';
  ctx.fillText('1.00',8,20);ctx.fillText(low.toFixed(2),8,128);
  ctx.beginPath();data.forEach((v,j)=>ctx.lineTo(x(j),y(v[1])));ctx.strokeStyle='#00796b';ctx.lineWidth=2;ctx.stroke();
  ctx.beginPath();ctx.arc(x(i),y(s),5,0,Math.PI*2);ctx.fillStyle='#bd5000';ctx.fill();
 }
 slider.oninput=draw;draw();
}
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="BenchSeq 输出目录")
    parser.add_argument("--short", required=True, type=Path, help="short baseline MP4")
    parser.add_argument("--long", required=True, type=Path, help="long baseline MP4")
    parser.add_argument("--cases", type=int, nargs=2, metavar=("SHORT", "LONG"), default=(None, None))
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "report" / "quality.html"
    try:
        if output.suffix.lower() != ".html":
            raise ValueError("输出文件名必须以 .html 结尾")
        items = list(select(args.root, args.cases))
        results = []
        for item, ref in zip(items, (args.short, args.long)):
            print(f"{item['seq']} #{item['num']} · {item['fps']:.2f} FPS · {item['video']}", flush=True)
            results.append(compare(item, ref))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render(results), encoding="utf-8")
        print(output)
    except (OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
