# CLIP ViT-B/32 と SigLIP 2 ViT-B/32-256 を、熊の検知で同じ素材・同じ数え方で比べる（ビルド機で。open_clip と GPU を使う）。
#   素材: clip_bear.py が作った {b32,s2}_{val,video,news}_ms.json と *_feats.npz（タイルごとの画像特徴）
#   言葉だけ: softmax（10 種類の言葉の中の「熊」）と、SigLIP 2 はシグモイド（「熊か？」だけを単独で）
#   層: タイルの「熊／熊以外」の線形 softmax（probe.py と同じ学習。検証用は同じカメラが分かれない 5 分割 CV、動画とニュースは全部で学習）
#   しきい値: 方法ごとに「町の画像（COCO）の誤報が 3%」になるところと、固定の 0.5 / 0.7 / 0.9
# usage: python siglip_compare.py labels_dir [out.npz]
import sys, os, re, json, zlib, numpy as np, torch, open_clip
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
LABDIR = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else "compare_views.npz"
XS, LAM, EPOCHS, LR = 10.0, 3e-4, 3000, 0.4
CLASSES = [
    ("bear", ["a photo of a bear", "a photo of a black bear walking", "a security camera image of a bear", "a night vision image of a bear"]),
    ("car", ["a photo of a car", "a photo of a parked car at night", "a security camera image of a car"]),
    ("person", ["a photo of a person", "a security camera image of a person walking"]),
    ("dog", ["a photo of a dog", "a security camera image of a dog"]),
    ("cat", ["a photo of a cat"]),
    ("deer", ["a photo of a deer"]),
    ("boar", ["a photo of a wild boar"]),
    ("raccoon", ["a photo of a raccoon"]),
    ("bird", ["a photo of a bird"]),
    ("empty", ["a security camera image of an empty driveway at night", "a photo of an empty room",
               "a photo of an empty street", "a photo of a forest with no animals", "a photo of grass and trees"]),
]
BEAR_JA = ["クマの写真", "防犯カメラに映ったクマ", "住宅街を歩くツキノワグマ", "夜の暗視カメラに映ったクマ"]
MODELS = {"CLIP": ("b32", "ViT-B-32-quickgelu", "openai"), "SigLIP2": ("s2", "ViT-B-32-SigLIP2-256", "webli")}

def load(prefix, k):
    d = json.load(open("%s_%s_ms.json" % (prefix, k)))
    z = np.load("%s_%s_ms_feats.npz" % (prefix, k))
    F = [z["arr_%d" % i].astype(np.float64) for i in range(len(z.files))]
    return d["items"], [f / np.linalg.norm(f, axis=1, keepdims=True) for f in F]

def view_labels(it):
    vs = it["views"]
    if not it["label"]: return [0] * len(vs)
    W_, H_ = vs[0]["box"][2], vs[0]["box"][3]
    n = os.path.splitext(os.path.basename(it["file"].replace("\\", "/")))[0]
    boxes = []
    for line in open(os.path.join(LABDIR, n + ".txt")):
        _, cx, cy, bw, bh = map(float, line.split()[:5])
        boxes.append(((cx - bw / 2) * W_, (cy - bh / 2) * H_, (cx + bw / 2) * W_, (cy + bh / 2) * H_))
    out = []
    for v in vs:
        x0, y0, x1, y1 = v["box"]; best = 0.0
        for bx0, by0, bx1, by1 in boxes:
            iw = max(0, min(x1, bx1) - max(x0, bx0)); ih = max(0, min(y1, by1) - max(y0, by0))
            best = max(best, iw * ih / max(1e-6, (bx1 - bx0) * (by1 - by0)))
        out.append(1 if best >= 0.6 else 0 if best <= 0.05 else -1)
    return out

def group(it):
    n = os.path.basename(it["file"].replace("\\", "/"))
    m = re.match(r"(lila_[^_]+(?:_[^_]+)?___[^_]+(?:_[^_]+)?)", n)
    return m.group(1) if m else n

def train(X, y):
    """probe.py と同じ（中心化・10 倍・熊あり／なしの重みの合計を同じに・全データの勾配降下）。GPU の float64 で"""
    X = torch.tensor(X, dtype=torch.float64, device="cuda"); yt = torch.tensor(y, device="cuda")
    mean = X.mean(0); Xc = (X - mean) * XS; N_, D = Xc.shape
    W = torch.zeros(D + 1, 2, dtype=torch.float64, device="cuda"); Y = torch.nn.functional.one_hot(yt, 2).double()
    npos = max(1, int((yt == 1).sum())); nneg = max(1, int((yt == 0).sum()))
    w = torch.where(yt == 1, 0.5 / npos, 0.5 / nneg).double()[:, None]
    for _ in range(EPOCHS):
        z = Xc @ W[:-1] + W[-1]; p = torch.softmax(z, 1)
        G = (p - Y) * w; g = torch.vstack([Xc.T @ G, G.sum(0, keepdim=True)]); g[:-1] += LAM * W[:-1]; W -= LR * g
    return mean.cpu().numpy(), W.cpu().numpy()

def prob(model, F):
    mean, W = model; z = ((F - mean) * XS) @ W[:-1] + W[-1]; z = z - z.max(-1, keepdims=True); p = np.exp(z); return p[..., 1] / p.sum(-1)

def vtruth(f):
    n = int(re.search(r"(\d+)\.jpg$", f).group(1))
    if "surveillance" in f:
        return "玄関", (1 if (160 <= n <= 360 or 660 <= n <= 860) else 0 if (n <= 140 or 390 <= n <= 640 or n >= 890) else None)
    return "図書館", (1 if n >= 21 else 0 if n <= 12 else None)

NAMES = {"lila": "森", "coco": "COCO熊", "coconeg": "町COCO", "xneg": "首都高夜", "inat": "iNat熊"}
COLS = ["ニュース熊", "玄関熊", "図書館熊", "iNat熊", "森熊", "玄関なし", "町COCO", "首都高夜", "森なし"]

def keys(items):
    ks = {}
    for k in ("val", "video", "news"):
        out = []
        for it in items[k]:
            if k == "val":
                src = os.path.basename(it["file"].replace("\\", "/")).split("_")[0]
                out.append(NAMES.get(src, src) + (("熊" if it["label"] else "なし") if src == "lila" else ""))
            elif k == "video":
                v, t = vtruth(it["file"]); out.append(None if t is None else v + ("熊" if t else "なし"))
            else: out.append("ニュース熊")
        ks[k] = out
    return ks

def table(scores, ks, th):
    """scores[k] = 画像ごとの view の点数の list → 列ごとの「どれかの view が th 以上」の割合（%）"""
    r = {}
    for k in ("val", "video", "news"):
        for key, s in zip(ks[k], scores[k]):
            if key is not None: r.setdefault(key, []).append(s.max() >= th)
    return {c: 100 * np.mean(r[c]) for c in COLS}

def th_for_town(scores, ks, target=3.0):
    """町 COCO の誤報がちょうど target % 以下になる一番低いしきい値"""
    town = np.sort([s.max() for key, s in zip(ks["val"], scores["val"]) if key == "町COCO"])[::-1]
    k = int(np.floor(len(town) * target / 100))
    return float(town[k]) + 1e-9 if k < len(town) else 0.0

results = {}
for name, (prefix, mn, pre) in MODELS.items():
    items, F = {}, {}
    for k in ("val", "video", "news"): items[k], F[k] = load(prefix, k)
    ks = keys(items)
    m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pre); m = m.cuda().eval(); tok = open_clip.get_tokenizer(mn)
    def T(ps):
        with torch.no_grad(): t = m.encode_text(tok(ps).cuda()); t = t / t.norm(dim=-1, keepdim=True)
        t = t.mean(0); return (t / t.norm()).cpu().numpy().astype(np.float64)
    TE = np.array([T(ps) for _, ps in CLASSES])
    bear_ja = T(CLASSES[0][1] + BEAR_JA)
    ls = float(m.logit_scale.exp()); lb = float(m.logit_bias) if getattr(m, "logit_bias", None) is not None else 0.0
    def softmax_bear(Fv, TE=TE):
        z = 100 * Fv @ TE.T; z = z - z.max(1, keepdims=True); p = np.exp(z); return p[:, 0] / p.sum(1)
    zs = {"言葉10(softmax)": {k: [softmax_bear(f) for f in F[k]] for k in F}}
    if name == "SigLIP2":
        sig = lambda Fv, t: 1 / (1 + np.exp(-(ls * Fv @ t + lb)))
        zs["熊だけ(sigmoid)"] = {k: [sig(f, TE[0]) for f in F[k]] for k in F}
        zs["熊だけ＋日本語(sigmoid)"] = {k: [sig(f, bear_ja) for f in F[k]] for k in F}
        TEJ = TE.copy(); TEJ[0] = bear_ja
        zs["言葉10＋日本語(softmax)"] = {k: [softmax_bear(f, TEJ) for f in F[k]] for k in F}
    # 層
    VL = [view_labels(it) for it in items["val"]]
    groups = np.array([zlib.crc32(group(it).encode()) % 5 for it in items["val"]])
    def samples(idx):
        Xs, ys = [], []
        for i in idx:
            for f, l in zip(F["val"][i], VL[i]):
                if l >= 0: Xs.append(f); ys.append(l)
        return np.array(Xs), np.array(ys)
    cv = [None] * len(items["val"])
    for k in range(5):
        mdl = train(*samples(np.where(groups != k)[0]))
        for i in np.where(groups == k)[0]: cv[i] = prob(mdl, F["val"][i])
        print(name, "CV", k, flush=True)
    full = train(*samples(range(len(items["val"]))))
    PR = {"val": cv, "video": [prob(full, f) for f in F["video"]], "news": [prob(full, f) for f in F["news"]]}
    meth = {"層": PR}
    for zn, Z in zs.items():
        meth[zn] = Z
        meth["平均(%s,層)" % zn] = {k: [(a + b) / 2 for a, b in zip(Z[k], PR[k])] for k in F}
    results[name] = (meth, ks)
    print("%s: logit_scale %.2f bias %.2f" % (name, ls, lb))

print("\n見つけた割合（熊）と誤報の割合（なし）。玄関なし＝黒い車のコマ。森なし＝森の自動撮影カメラの熊以外")
hdr = "%-8s %-28s %8s " % ("モデル", "方法", "しきい値") + " ".join("%8s" % c for c in COLS)
for mode in ("町COCOの誤報3%", "固定"):
    print("\n==== しきい値: " + mode); print(hdr)
    for name, (meth, ks) in results.items():
        for mn_, S in meth.items():
            ths = [th_for_town(S, ks)] if mode != "固定" else [0.5, 0.7, 0.9]
            for th in ths:
                r = table(S, ks, th)
                print("%-8s %-28s %8.4f " % (name, mn_, th) + " ".join("%7.1f%%" % r[c] for c in COLS))
np.savez(OUT, **{"%s|%s|%s" % (n, mth, k): np.array(S[k], dtype=object) for n, (meth, ks) in results.items() for mth, S in meth.items() for k in S}, allow_pickle=True)
