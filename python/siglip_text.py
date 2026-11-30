"""siglip_text: SigLIP 2 ViT-B/32-256 の言葉側（numpy ＋ HF tokenizers。torch なし）。C++ 版 cpp/siglip_text.hpp と同じ計算。
open_clip の HFTokenizer(clean="canonicalize") と TextTransformer(pool_type="last", 因果マスクなし) に合わせてある。
  python siglip_text.py text_weights.bin tokenizer.json "文" ...   → トークン列と特徴の先頭
"""
import sys, os, html, string, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clipvit, clipvit_text

CTX = 64
_PUNCT = str.maketrans("", "", string.punctuation)

def clean(text):
    """open_clip の _clean_canonicalize: basic_clean（ftfy・html.unescape 2 回・strip。clipvit_text と同じ）のあと
    canonicalize_text（_ を空白に、ASCII の記号を消す、小文字、空白をまとめる）"""
    text = html.unescape(html.unescape(clipvit_text._ftfy_lite(text))).strip()
    text = text.replace("_", " ").translate(_PUNCT).lower()
    return " ".join(text.split()).strip()

class Tokenizer:
    def __init__(self, path):
        from tokenizers import Tokenizer as T
        self.t = T.from_file(path)
    def encode(self, text):
        """64 個にそろえた ID（末尾は 0 で埋める。長すぎるときは EOS を残して切る）"""
        ids = self.t.encode(clean(text)).ids
        if len(ids) > CTX: ids = ids[:CTX - 1] + [ids[-1]]
        return ids + [0] * (CTX - len(ids))

def encode_text(w, ids):
    """ids: 64 個 → 正規化前の 768 次元"""
    D = 768; Hh = 12; E = 1e-6
    t = w["token_embedding.weight"][np.asarray(ids)] + w["positional_embedding"]
    for i in range(12):
        p = "transformer.resblocks.%d." % i
        h = clipvit._ln(t, w[p + "ln_1.weight"], w[p + "ln_1.bias"], E)
        qkv = h @ w[p + "attn.in_proj_weight"].T + w[p + "attn.in_proj_bias"]
        o = clipvit._attn(qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:], Hh)
        t = t + o @ w[p + "attn.out_proj.weight"].T + w[p + "attn.out_proj.bias"]
        h = clipvit._ln(t, w[p + "ln_2.weight"], w[p + "ln_2.bias"], E)
        h = clipvit._gelu_tanh(h @ w[p + "mlp.c_fc.weight"].T + w[p + "mlp.c_fc.bias"])
        t = t + h @ w[p + "mlp.c_proj.weight"].T + w[p + "mlp.c_proj.bias"]
    x = clipvit._ln(t[-1:], w["ln_final.weight"], w["ln_final.bias"], E)    # 最後の位置（埋め草の位置でも）
    return (x @ w["text_projection.weight"].T + w["text_projection.bias"])[0].astype(np.float32)

def embed(w, tk, prompts):
    """文ごとに正規化して平均し、もう一度正規化（clipvit_text.embed と同じ）"""
    v = np.zeros(768)
    for p in prompts:
        f = encode_text(w, tk.encode(p)).astype(np.float64); v += f / np.linalg.norm(f)
    return v / np.linalg.norm(v)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 4: print(__doc__); sys.exit(1)
    w = clipvit.load_weights(sys.argv[1]); tk = Tokenizer(sys.argv[2])
    for s in sys.argv[3:]:
        ids = tk.encode(s); f = encode_text(w, ids)
        print(s, [i for i in ids if i], " ".join("%.5f" % v for v in f[:6]))
