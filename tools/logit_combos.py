# siglip_compare.py が保存した view ごとの点数（compare_views.npz）を、対数オッズ（logit）の重みつき和で組み合わせて比べる。
#   点数 = σ(a·logit(言葉) + logit(層))。シグモイドの「熊だけ」は確率がとても小さいので、平均だと層に埋もれる。logit なら形が効く。
#   しきい値は方法ごとに「町 COCO の誤報 3%」にそろえる（siglip_compare.py と同じ）。
# usage: python logit_combos.py labels_dir compare_views.npz
import sys, numpy as np, runpy
sys.argv = [sys.argv[0], sys.argv[1]] + sys.argv[2:]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
src = open(__file__.replace("logit_combos.py", "siglip_compare.py"), encoding="utf-8").read()
helpers = src.split("results = {}")[0]          # 関数と定数だけ使う（計算はしない）
g = {"__name__": "helpers"}; exec(helpers, g)
Z = np.load(sys.argv[2], allow_pickle=True)
get = lambda m, meth: {k: [np.asarray(x, float) for x in Z["%s|%s|%s" % (m, meth, k)]] for k in ("val", "video", "news")}
items = {k: g["load"]("s2", k)[0] for k in ("val", "video", "news")}
ks = g["keys"](items)
lg = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9)) - np.log(np.clip(1 - p, 1e-9, 1))
def comb(A, P, a): return {k: [1 / (1 + np.exp(-(a * lg(x) + lg(y)))) for x, y in zip(A[k], P[k])] for k in A}
COLS = g["COLS"]
print("%-34s %8s " % ("方法（SigLIP 2、町COCOの誤報3%）", "しきい値") + " ".join("%8s" % c for c in COLS))
P = get("SigLIP2", "層")
for zn in ("熊だけ＋日本語(sigmoid)", "熊だけ(sigmoid)", "言葉10＋日本語(softmax)"):
    A = get("SigLIP2", zn)
    for a in (0.25, 0.5, 1.0, 2.0):
        S = comb(A, P, a); th = g["th_for_town"](S, ks); r = g["table"](S, ks, th)
        print("%-34s %8.4f " % ("%s×%.2f＋層" % (zn, a), th) + " ".join("%7.1f%%" % r[c] for c in COLS))
