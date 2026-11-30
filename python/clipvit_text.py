"""clipvit_text: CLIP ViT-B/32（OpenAI）のテキスト側を numpy と標準ライブラリだけで動かす（C++ 版 cpp/clipvit_text.hpp と同じ計算）。
トークナイザは open_clip の SimpleTokenizer と同じ手順。ただし ftfy は、効き目のある部分だけを同じ規則で書き直している:
  NFC・曲がった引用符を直す・合字を分ける・全角英数と半角カナを直す・制御文字を消す（文字化けの修復はしない）
HTML の実体参照は open_clip と同じく html.unescape を 2 回。

  python clipvit_text.py text_weights.bin merges.txt "a photo of a cat" ...   トークン列と特徴の先頭を出す
"""
import sys, os, html, unicodedata, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clipvit

SOT, EOT, CONTEXT = 49406, 49407, 77

# ---------------- 掃除（ftfy の一部 + html.unescape + 空白 + 小文字）
_CONTROL = set(list(range(0x00, 0x09)) + [0x0B] + list(range(0x0E, 0x20)) + [0x7F] + list(range(0x206A, 0x2070)) +
               [0xFEFF] + list(range(0xFFF9, 0xFFFD)) + list(range(0x1D173, 0x1D17B)) + list(range(0xE0000, 0xE0080)))
_LIGATURES = [0x0132, 0x0133, 0x0149, 0x01F1, 0x01F2, 0x01F3, 0x01C4, 0x01C5, 0x01C6, 0x01C7, 0x01C8, 0x01C9, 0x01CA,
              0x01CB, 0x01CC] + list(range(0xFB00, 0xFB07))

def _ftfy_lite(t):
    out = []
    for ch in t:
        c = ord(ch)
        if c in _CONTROL: continue
        if c == 0x02BC or 0x2018 <= c <= 0x201B: out.append("'"); continue          # uncurl_quotes
        if 0x201C <= c <= 0x201F: out.append('"'); continue
        if c in _LIGATURES: out.append(unicodedata.normalize("NFKC", ch)); continue  # fix_latin_ligatures
        if c == 0x3000: out.append(" "); continue                                     # fix_character_width
        if 0xFF01 <= c <= 0xFFEF: out.append(unicodedata.normalize("NFKC", ch)); continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))

def clean(text):
    # html.unescape は標準ライブラリのものをそのまま使う（C++ は同じ表 model/html5_entities.txt と同じ規則）
    t = html.unescape(html.unescape(_ftfy_lite(text))).strip()
    return " ".join(t.split()).lower()

# ---------------- 区切り（正規表現 '<sot>|<eot>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+' と同じ順で手で調べる）
_SPECIAL = ["<start_of_text>", "<end_of_text>"]
_CONTR = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
def _cat(ch): return unicodedata.category(ch)[0]
def pieces(t):
    out = []; i = 0; n = len(t)
    while i < n:
        for s in _SPECIAL + _CONTR:
            if t.startswith(s, i): out.append(s); i += len(s); break
        else:
            c = _cat(t[i])
            if c == "L":
                j = i + 1
                while j < n and _cat(t[j]) == "L": j += 1
                out.append(t[i:j]); i = j
            elif c == "N":
                out.append(t[i]); i += 1
            elif t[i].isspace():
                i += 1
            else:
                j = i + 1
                while j < n and not t[j].isspace() and _cat(t[j]) not in ("L", "N"): j += 1
                out.append(t[i:j]); i = j
    return out

# ---------------- BPE
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

class Tokenizer:
    def __init__(self, merges_path):
        merges = [tuple(l.split()) for l in open(merges_path, encoding="utf-8").read().split("\n") if l]
        self.byte_encoder = bytes_to_unicode()
        vocab = list(self.byte_encoder.values()); vocab += [v + "</w>" for v in vocab]
        vocab += ["".join(m) for m in merges]; vocab += _SPECIAL
        self.encoder = {v: i for i, v in enumerate(vocab)}
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.cache = {s: s for s in _SPECIAL}

    def bpe(self, token):
        if token in self.cache: return self.cache[token]
        word = list(token[:-1]) + [token[-1] + "</w>"]
        while len(word) > 1:
            best, bi = None, -1
            for k in range(len(word) - 1):
                r = self.ranks.get((word[k], word[k + 1]))
                if r is not None and (best is None or r < best): best, bi = r, k
            if best is None: break
            a, b = word[bi], word[bi + 1]
            nw = []; k = 0
            while k < len(word):   # 同じ組をまとめて左から結合（open_clip と同じ）
                if k < len(word) - 1 and word[k] == a and word[k + 1] == b: nw.append(a + b); k += 2
                else: nw.append(word[k]); k += 1
            word = nw
        res = " ".join(word); self.cache[token] = res
        return res

    def encode(self, text):
        """開始・終了の印つき、77 個を超えたら切って最後を終了の印にする（詰め物の 0 は付けない）"""
        ids = [SOT]
        for p in pieces(clean(text)):
            tok = "".join(self.byte_encoder[b] for b in p.encode("utf-8"))
            ids += [self.encoder[t] for t in self.bpe(tok).split(" ")]
        ids.append(EOT)
        if len(ids) > CONTEXT: ids = ids[:CONTEXT]; ids[-1] = EOT
        return ids

# ---------------- テキストの Transformer（width 512、8 ヘッド、12 層、因果マスク、QuickGELU）
def _ln(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b

def encode_text(w, ids):
    """ids: encode() の出力 → 正規化前の 512 次元。因果マスクなので、終了の印より後ろは計算しなくても同じ"""
    D, H = 512, 8; hd = D // H
    e = int(np.argmax(ids)); ids = ids[:e + 1]; N = len(ids)
    x = w["token_embedding.weight"][ids] + w["positional_embedding"][:N]
    mask = np.triu(np.full((N, N), -np.inf, np.float32), 1)
    for i in range(12):
        p = "transformer.resblocks.%d." % i
        h = _ln(x, w[p + "ln_1.weight"], w[p + "ln_1.bias"])
        qkv = h @ w[p + "attn.in_proj_weight"].T + w[p + "attn.in_proj_bias"]
        q, k, v = (qkv[:, j * D:(j + 1) * D].reshape(N, H, hd).transpose(1, 0, 2) for j in range(3))
        a = (q @ k.transpose(0, 2, 1)) / np.sqrt(hd) + mask
        a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        o = (a @ v).transpose(1, 0, 2).reshape(N, D)
        x = x + o @ w[p + "attn.out_proj.weight"].T + w[p + "attn.out_proj.bias"]
        h = _ln(x, w[p + "ln_2.weight"], w[p + "ln_2.bias"])
        h = h @ w[p + "mlp.c_fc.weight"].T + w[p + "mlp.c_fc.bias"]
        h = h * (1.0 / (1.0 + np.exp(-1.702 * h)))
        x = x + h @ w[p + "mlp.c_proj.weight"].T + w[p + "mlp.c_proj.bias"]
    x = _ln(x[e], w["ln_final.weight"], w["ln_final.bias"])
    return (x @ w["text_projection"]).astype(np.float32)

def embed(w, tok, prompts):
    """言葉のリスト → 平均して正規化した 1 本のベクトル（make_text.py と同じ作り方）"""
    T = np.array([encode_text(w, tok.encode(p)) for p in prompts], np.float64)
    T /= np.linalg.norm(T, axis=1, keepdims=True); t = T.mean(0)
    return t / np.linalg.norm(t)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 4: print(__doc__); sys.exit(1)
    w = clipvit.load_weights(sys.argv[1]); tok = Tokenizer(sys.argv[2])
    for t in sys.argv[3:]:
        ids = tok.encode(t); f = encode_text(w, ids)
        print(repr(t), ids, " ".join("%.5f" % v for v in f[:6]), "...")
