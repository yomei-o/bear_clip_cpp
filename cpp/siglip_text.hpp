// siglip_text.hpp — SigLIP 2 ViT-B/32-256 の言葉側: 掃除＋Gemma のトークナイザ（tokenizers_cpp）と Transformer。
// python/siglip_text.py と同じ計算。open_clip の HFTokenizer(clean="canonicalize") と
// TextTransformer(pool_type="last", 因果マスクなし, LayerNorm eps 1e-6, GELU tanh) に合わせてある。
#pragma once
#include "clipvit_text.hpp"
#include "tokenizers.hpp"
#include <memory>

namespace clipvit {

constexpr int SIG_CONTEXT = 64;

class SigTokenizer {
public:
    // tokenizer_json: siglip2_tokenizer.json、entities: model/html5_entities.txt の中身
    void load(const std::string& tokenizer_json, const std::string& entities) {
        cl_.load("", entities);
        t_ = std::make_unique<tok::hf::Tokenizer>(tok::hf::Tokenizer::from_json(tokenizer_json));
    }

    // open_clip の _clean_canonicalize: basic_clean のあと、_ を空白に、ASCII の記号を消す、小文字、空白をまとめる
    std::string clean(const std::string& text) const {
        static const std::string punct = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
        tok::u32string t = cl_.basic_clean(text), u;
        for (uint32_t c : t) {
            if (c == '_') c = ' ';
            else if (c < 128 && punct.find((char)c) != std::string::npos) continue;
            u.push_back(c);
        }
        u = TextTokenizer::py_lower(u);
        tok::u32string out; bool pending = false;
        for (uint32_t c : u) {
            if (TextTokenizer::py_space(c)) { pending = !out.empty(); continue; }
            if (pending) { out.push_back(' '); pending = false; }
            out.push_back(c);
        }
        return tok::to_utf8(out);
    }

    // 64 個にそろえた ID（末尾は 0 で埋める。長すぎるときは最後の EOS を残して切る）
    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids = t_->encode(clean(text)).ids;
        if ((int)ids.size() > SIG_CONTEXT) { int last = ids.back(); ids.resize(SIG_CONTEXT); ids.back() = last; }
        ids.resize(SIG_CONTEXT, 0);
        return ids;
    }

private:
    TextTokenizer cl_;
    std::unique_ptr<tok::hf::Tokenizer> t_;
};

// ids: 64 個 → 正規化前の 768 次元（最後の位置を取る。埋め草の位置も含めて全部を見合う）
inline std::vector<float> encode_siglip_text(const Weights& w, const std::vector<int>& ids) {
    const int D = 768, H = 12, N = (int)ids.size();
    const double E = 1e-6;
    const Tensor& te = w.at("token_embedding.weight"); const auto& pe = w.at("positional_embedding").f;
    std::vector<float> t((size_t)N * D), h((size_t)N * D);
    for (int i = 0; i < N; i++)
        for (int d = 0; d < D; d++) {
            float v = te.quant ? te.q[(size_t)d * te.shape[0] + ids[i]] * te.scale[ids[i]] : te.f[(size_t)ids[i] * D + d];
            t[(size_t)i * D + d] = v + pe[(size_t)i * D + d];
        }
    std::vector<float> qkv((size_t)N * 3 * D), att((size_t)N * D), tmp((size_t)N * D), mlp((size_t)N * 4 * D);
    for (int L = 0; L < 12; L++) {
        std::string p = "transformer.resblocks." + std::to_string(L) + ".";
        layernorm_(t.data(), N, D, w.at(p + "ln_1.weight"), w.at(p + "ln_1.bias"), h.data(), E);
        linear_(h.data(), N, D, w.at(p + "attn.in_proj_weight"), &w.at(p + "attn.in_proj_bias"), qkv.data());
        attn_(qkv.data(), N, 3 * D, qkv.data() + D, qkv.data() + 2 * D, N, 3 * D, D, H, att.data());
        linear_(att.data(), N, D, w.at(p + "attn.out_proj.weight"), &w.at(p + "attn.out_proj.bias"), tmp.data());
        for (size_t i = 0; i < t.size(); i++) t[i] += tmp[i];
        layernorm_(t.data(), N, D, w.at(p + "ln_2.weight"), w.at(p + "ln_2.bias"), h.data(), E);
        linear_(h.data(), N, D, w.at(p + "mlp.c_fc.weight"), &w.at(p + "mlp.c_fc.bias"), mlp.data());
        for (auto& v : mlp) v = gelu_tanh_(v);
        linear_(mlp.data(), N, 4 * D, w.at(p + "mlp.c_proj.weight"), &w.at(p + "mlp.c_proj.bias"), tmp.data());
        for (size_t i = 0; i < t.size(); i++) t[i] += tmp[i];
    }
    std::vector<float> c(D), f(D);
    layernorm_(&t[(size_t)(N - 1) * D], 1, D, w.at("ln_final.weight"), w.at("ln_final.bias"), c.data(), E);
    linear_(c.data(), 1, D, w.at("text_projection.weight"), &w.at("text_projection.bias"), f.data());
    return f;
}

// 言葉のリスト → それぞれ正規化して平均し、もう一度正規化した 1 本（clipvit::embed と同じ作り方）
inline std::vector<double> siglip_embed(const Weights& w, const SigTokenizer& tk, const std::vector<std::string>& prompts) {
    std::vector<double> acc(768, 0.0);
    for (const auto& p : prompts) {
        auto f = encode_siglip_text(w, tk.encode(p));
        double n = 0; for (float v : f) n += (double)v * v; n = std::sqrt(n);
        for (int i = 0; i < 768; i++) acc[i] += f[i] / n;
    }
    double n = 0; for (double v : acc) n += v * v; n = std::sqrt(n);
    for (auto& v : acc) v /= n;
    return acc;
}

}  // namespace clipvit
