# bear_cli frames の結果（*_scores.json）から、コマごとの警報の割合と、鳴ったタイルの位置の一覧画像を作る。
#   数字だけでなく「どこで鳴ったか」を見るため（bear_det_cpp の反省）。正解のコマ番号は video_metrics.py と同じ。
# usage: python scores_sheet.py scores.json frames_dir surveillance|library threshold out.jpg
import sys, json, numpy as np
from PIL import Image, ImageDraw
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
d = json.load(open(sys.argv[1])); root, vid, th, out = sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]

def truth(n):
    if vid == "surveillance":
        if 160 <= n <= 360 or 660 <= n <= 860: return 1
        if n <= 140 or 390 <= n <= 640 or n >= 890: return 0
        return None
    return 1 if n >= 21 else 0 if n <= 12 else None

rows = {}; alarms = []
for f in d["frames"]:
    n = f["frame"]; best = max(f["views"], key=lambda v: v[4]); t = truth(n)
    if t is not None: rows.setdefault(t, []).append(best[4] >= th)
    if best[4] >= th: alarms.append((n, t, [v for v in f["views"] if v[4] >= th]))
for t, name in ((1, "熊のコマ"), (0, "熊なしのコマ")):
    if t in rows: print("%s: %d / %d コマで鳴った（%.1f%%）" % (name, sum(rows[t]), len(rows[t]), 100 * np.mean(rows[t])))
# 熊なしで鳴ったコマは全部、熊ありは等間隔に最大 16 コマ
neg = [a for a in alarms if a[1] == 0]; pos = [a for a in alarms if a[1] == 1]
pos = [pos[i] for i in np.linspace(0, len(pos) - 1, min(16, len(pos))).astype(int)] if pos else []
sel = neg + pos
if not sel: print("鳴ったコマなし"); sys.exit()
tw, cols = 320, 4; ims = []
for n, t, vs in sel:
    im = Image.open("%s/%04d.jpg" % (root, n)).convert("RGB"); g = ImageDraw.Draw(im)
    for x0, y0, x1, y1, s in vs: g.rectangle([x0, y0, x1, y1], outline=(255, 45, 85), width=6)
    g.rectangle([0, 0, 260, 44], fill=(0, 0, 0)); g.text((8, 8), "%04d %s %.2f" % (n, "bear" if t == 1 else "NO BEAR" if t == 0 else "?", max(v[4] for v in vs)), fill=(255, 255, 255))
    ims.append(im.resize((tw, round(im.height * tw / im.width))))
h = ims[0].height; sheet = Image.new("RGB", (tw * cols, h * ((len(ims) + cols - 1) // cols)), (30, 30, 30))
for i, im in enumerate(ims): sheet.paste(im, ((i % cols) * tw, (i // cols) * h))
sheet.save(out, quality=85); print("熊なしで鳴ったコマ %d、熊ありの見本 %d -> %s" % (len(neg), len(pos), out))
