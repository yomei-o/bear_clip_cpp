"""bear: CLIP / SigLIP 2（clipvit.py。どちらかは重みで見分ける）で写真の中の熊を探す（C++ 版 cpp/bear.hpp と同じ計算）。
  python bear.py train  train.feats text.json head.json [lam epochs lr]
  python bear.py detect weights.bin head.json image... [--views] [--feat]
  python bear.py text   text_weights.bin merges.txt|tokenizer.json text_src.json text.json   言葉のベクトル（numpy だけ）
SigLIP 2 は、言葉の点数がシグモイド σ(scale·cos + bias)、組み合わせが σ(weight·logit(言葉) + logit(層))（head.json の "sigmoid"）。
"""
import sys, os, json, struct, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clipvit

XS = 10.0
LAM, EPOCHS, LR = 3e-4, 3000, 0.4

def views(w, h, scales):
    """画面全体と、短辺の scale 倍の正方形タイル（縦横に 1/4 ずつ重ねる）"""
    out = [(0, 0, w, h)]
    for sc in scales:
        s = int(min(w, h) * sc)
        nx = max(2, int(math.ceil((w - s) / (s * 0.75))) + 1); ny = max(2, int(math.ceil((h - s) / (s * 0.75))) + 1)
        for j in range(ny):
            for i in range(nx):
                x = round(i * (w - s) / (nx - 1)); y = round(j * (h - s) / (ny - 1))
                out.append((x, y, x + s, y + s))
    return out

def normalize(f):
    f = np.asarray(f, np.float64); return f / np.sqrt((f * f).sum())

def score(m, x):
    """x: 正規化済みの特徴 → (言葉の点数, 層の点数, 組み合わせた点数)"""
    zr = ((x - m["mean"]) * XS) @ m["W"][:-1] + m["W"][-1]; pl = zr[1] - zr[0]
    z = np.exp(zr - zr.max()); probe = z[1] / z.sum()
    g = m.get("sigmoid")
    if g:
        zl = g["scale"] * (m["text"][m["alarm"]] @ x) + g["bias"]; zs = 1 / (1 + np.exp(-zl))
        return float(zs), float(probe), float(1 / (1 + np.exp(-(g["weight"] * zl + pl))))
    lg = m["logit"] * (m["text"] @ x); lg = np.exp(lg - lg.max()); zs = lg[m["alarm"]] / lg.sum()
    return float(zs), float(probe), float((zs + probe) / 2)

def score_box(w, m, rgb, box):
    x0, y0, x1, y1 = box
    return score(m, normalize(clipvit.encode_image(w, clipvit.preprocess_for(w, rgb[y0:y1, x0:x1], "pad"))))

def train(Xn, y, lam=LAM, epochs=EPOCHS, lr=LR):
    """熊あり／なしの重みの合計がそれぞれ 0.5 の 2 クラス softmax、全データの勾配降下"""
    mean = Xn.mean(0); X = (Xn - mean) * XS; N, D = X.shape
    W = np.zeros((D + 1, 2)); Y = np.eye(2)[y]
    w = np.where(y == 1, 0.5 / max(1, (y == 1).sum()), 0.5 / max(1, (y == 0).sum()))[:, None]
    for _ in range(epochs):
        z = X @ W[:-1] + W[-1]; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        G = (p - Y) * w; g = np.vstack([X.T @ G, G.sum(0, keepdims=True)]); g[:-1] += lam * W[:-1]; W -= lr * g
    return mean, W

def load_feats(path):
    b = open(path, "rb").read(); assert b[:4] == b"BRTF"
    N, D = struct.unpack_from("<II", b, 4)
    F = np.frombuffer(b, np.float32, N * D, 12).reshape(N, D)
    y = np.frombuffer(b, np.int32, N, 12 + 4 * N * D)
    return F, y.astype(int)

def load_model(path):
    j = json.load(open(path, encoding="utf-8")); D = j["dim"]
    names = [c["name"] for c in j["classes"]]
    return {"names": names, "text": np.array([c["emb"] for c in j["classes"]]), "logit": j["logit_scale"],
            "alarm": names.index(j["alarm"]), "mean": np.array(j["mean"]), "W": np.array(j["W"]).reshape(D + 1, 2),
            "threshold": j["threshold"], "scales": j["scales"], "sigmoid": j.get("sigmoid")}

def save_model(path, text_json, mean, W, note, threshold=0.7, scales=(0.667, 0.4)):
    t = json.load(open(text_json, encoding="utf-8"))
    j = {"note": note, "dim": len(mean), "logit_scale": t["logit_scale"], "threshold": t.get("threshold", threshold), "scales": list(scales),
         "alarm": t["alarm"]}
    if "sigmoid" in t: j["sigmoid"] = t["sigmoid"]
    j.update({"classes": [{"name": c["name"], "emb": c["emb"]} for c in t["classes"]],
         "mean": [float(v) for v in mean], "W": [float(v) for v in W.ravel()]})
    json.dump(j, open(path, "w", encoding="utf-8"))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    if a and a[0] == "train" and len(a) in (4, 7):
        lam, ep, lr = (float(a[4]), int(a[5]), float(a[6])) if len(a) == 7 else (LAM, EPOCHS, LR)
        F, y = load_feats(a[1]); Xn = F.astype(np.float64)
        mean, W = train(Xn, y, lam, ep, lr)
        note = "trained by Python on %d views, lam=%g epochs=%d lr=%g" % (len(y), lam, ep, lr)
        save_model(a[3], a[2], mean, W, note); print(note, "->", a[3])
    elif a and a[0] == "detect" and len(a) >= 4:
        from PIL import Image
        w = clipvit.load_weights(a[1]); m = load_model(a[2])
        for fn in [x for x in a[3:] if not x.startswith("--")]:
            rgb = np.asarray(Image.open(fn).convert("RGB")); H, W_ = rgb.shape[:2]
            vs = views(W_, H, m["scales"])
            if "--feat" in a:   # 突き合わせ用: view ごとの特徴
                for b in vs:
                    x0, y0, x1, y1 = b
                    f = clipvit.encode_image(w, clipvit.preprocess_for(w, rgb[y0:y1, x0:x1], "pad"))
                    print(" ".join("%.6f" % v for v in f))
                continue
            sc = [score_box(w, m, rgb, b) for b in vs]
            k = int(np.argmax([s[2] for s in sc]))
            print("%s\tbear=%s score=%.4f (zs=%.4f probe=%.4f) box=%s" % (fn, "YES" if sc[k][2] >= m["threshold"] else "no", sc[k][2], sc[k][0], sc[k][1], vs[k]))
            if "--views" in a:
                for b, s in zip(vs, sc): print("  %s %.4f %.4f %.4f" % (b, *s))
    elif a and a[0] == "text" and len(a) == 5:
        import clipvit_text, siglip_text
        sig = a[2].endswith(".json"); mod = siglip_text if sig else clipvit_text
        tw = clipvit.load_weights(a[1]); tk = mod.Tokenizer(a[2]); src = json.load(open(a[3], encoding="utf-8"))
        out = {"model": "SigLIP 2 ViT-B/32-256 (webli)" if sig else "openai CLIP ViT-B/32 (quickgelu)", "alarm": src["alarm"], "logit_scale": 100.0}
        if sig: out["threshold"] = src["threshold"]; out["sigmoid"] = src["sigmoid"]
        out["classes"] = [{"name": n, "emb": [round(float(v), 7) for v in mod.embed(tw, tk, ps)]} for n, ps in src["classes"]]
        json.dump(out, open(a[4], "w", encoding="utf-8"), ensure_ascii=False); print(len(out["classes"]), "classes ->", a[4])
    else:
        print(__doc__); sys.exit(1)
