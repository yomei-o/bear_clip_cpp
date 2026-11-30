// clipvit_text.hpp — CLIP ViT-B/32（OpenAI）のテキスト側: トークナイザと Transformer。python/clipvit_text.py と同じ計算。
// トークナイザは open_clip の SimpleTokenizer と同じ手順（ftfy は効き目のある部分だけ、html.unescape は Python と同じ規則）。
// Unicode の表は tokenizers_cpp の tok_unicode.hpp。
#pragma once
#include "clipvit.hpp"
#include "tok_unicode.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <sstream>
#include <cstring>
#include <algorithm>

namespace clipvit {

constexpr int TEXT_SOT = 49406, TEXT_EOT = 49407, TEXT_CONTEXT = 77;

class TextTokenizer {
public:
    // merges: model/clip_merges.txt、entities: model/html5_entities.txt の中身
    void load(const std::string& merges, const std::string& entities) {
        // バイト → 文字（bytes_to_unicode と同じ並び）
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; b++) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.push_back(b);
        std::vector<uint32_t> cs(bs.begin(), bs.end());
        int n = 0;
        for (int b = 0; b < 256; b++)
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + n++); }
        byte_enc_.assign(256, "");
        std::vector<std::string> vocab;
        for (size_t i = 0; i < bs.size(); i++) { std::string s; tok::append_utf8(s, cs[i]); byte_enc_[bs[i]] = s; vocab.push_back(s); }
        for (size_t i = 0; i < bs.size(); i++) vocab.push_back(vocab[i] + "</w>");
        std::istringstream in(merges); std::string line; int rank = 0;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == 13) line.pop_back();   // CRLF で取り出された場合
            if (line.empty()) continue;
            size_t sp = line.find(' ');
            ranks_[line] = rank++;                                   // "a b" をそのまま鍵にする
            vocab.push_back(line.substr(0, sp) + line.substr(sp + 1));
        }
        vocab.push_back("<start_of_text>"); vocab.push_back("<end_of_text>");
        for (size_t i = 0; i < vocab.size(); i++) encoder_[vocab[i]] = (int)i;
        std::istringstream ein(entities);
        while (std::getline(ein, line)) {
            if (!line.empty() && line.back() == 13) line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            size_t tab = line.find('\t');
            tok::u32string name = tok::decode_utf8(line.substr(0, tab)), val;
            std::istringstream vs(line.substr(tab + 1)); std::string hx;
            while (vs >> hx) val.push_back((uint32_t)std::stoul(hx, nullptr, 16));
            html5_[key_(name)] = val;
        }
    }

    // 開始・終了の印つき。77 個を超えたら切って最後を終了の印にする（詰め物の 0 は付けない）
    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids{TEXT_SOT};
        for (const tok::u32string& p : pieces_(clean(text))) {
            std::string bytes = tok::to_utf8(p), t;
            for (unsigned char b : bytes) t += byte_enc_[b];
            for (const std::string& s : bpe_(t)) ids.push_back(encoder_.at(s));
        }
        ids.push_back(TEXT_EOT);
        if ((int)ids.size() > TEXT_CONTEXT) { ids.resize(TEXT_CONTEXT); ids.back() = TEXT_EOT; }
        return ids;
    }

    // ftfy（一部）→ html.unescape ×2 → 前後の空白を落とす → 空白をまとめる → 小文字
    tok::u32string clean(const std::string& text) const {
        tok::u32string t = unescape_(unescape_(ftfy_lite_(tok::decode_utf8(text))));
        tok::u32string out; bool pending = false;
        for (uint32_t c : t) {
            if (py_space(c)) { pending = !out.empty(); continue; }
            if (pending) { out.push_back(' '); pending = false; }
            out.push_back(c);
        }
        return lower_(out);
    }

    // open_clip の basic_clean: ftfy（一部）→ html.unescape ×2 → 前後の空白を落とす（SigLIP 2 の掃除の前半）
    tok::u32string basic_clean(const std::string& text) const {
        tok::u32string t = unescape_(unescape_(ftfy_lite_(tok::decode_utf8(text))));
        size_t a = 0, b = t.size();
        while (a < b && py_space(t[a])) a++;
        while (b > a && py_space(t[b - 1])) b--;
        return tok::u32string(t.begin() + a, t.begin() + b);
    }
    // Python の str.lower
    static tok::u32string py_lower(const tok::u32string& s) { return lower_(s); }

    // Python の str.isspace（White_Space に U+001C〜001F を足したもの）
    static bool py_space(uint32_t c) { return tok::is_white_space(c) || (c >= 0x1C && c <= 0x1F); }

private:
    std::vector<std::string> byte_enc_;
    std::unordered_map<std::string, int> encoder_, ranks_;
    std::unordered_map<std::string, tok::u32string> html5_;
    mutable std::unordered_map<std::string, std::vector<std::string>> cache_;

    static std::string key_(const tok::u32string& s) { return tok::to_utf8(s); }

    static bool control_(uint32_t c) {
        return c <= 0x08 || c == 0x0B || (c >= 0x0E && c <= 0x1F) || c == 0x7F || (c >= 0x206A && c <= 0x206F) || c == 0xFEFF ||
               (c >= 0xFFF9 && c <= 0xFFFC) || (c >= 0x1D173 && c <= 0x1D17A) || (c >= 0xE0000 && c <= 0xE007F);
    }
    static bool ligature_(uint32_t c) {
        return c == 0x0132 || c == 0x0133 || c == 0x0149 || (c >= 0x01F1 && c <= 0x01F3) || (c >= 0x01C4 && c <= 0x01CC) || (c >= 0xFB00 && c <= 0xFB06);
    }
    static tok::u32string ftfy_lite_(const tok::u32string& s) {
        tok::u32string o;
        for (uint32_t c : s) {
            if (control_(c)) continue;
            if (c == 0x02BC || (c >= 0x2018 && c <= 0x201B)) { o.push_back('\''); continue; }
            if (c >= 0x201C && c <= 0x201F) { o.push_back('"'); continue; }
            if (c == 0x3000) { o.push_back(' '); continue; }
            if (ligature_(c) || (c >= 0xFF01 && c <= 0xFFEF)) { auto k = tok::nfkc({c}); o.insert(o.end(), k.begin(), k.end()); continue; }
            o.push_back(c);
        }
        return tok::nfc(o);
    }

    // Python の html.unescape と同じ: &(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)
    static uint32_t invalid_charref_(uint32_t n) {
        static const uint32_t cp1252[32] = {0x20AC, 0x81, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x8D, 0x017D, 0x8F,
                                            0x90, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x9D, 0x017E, 0x0178};
        if (n == 0) return 0xFFFD;
        if (n == 0x0D) return '\r';
        if (n >= 0x80 && n <= 0x9F) return cp1252[n - 0x80];
        return 0;
    }
    static bool invalid_codepoint_(uint32_t n) {
        return (n >= 0x1 && n <= 0x8) || n == 0xB || (n >= 0xE && n <= 0x1F) || (n >= 0x7F && n <= 0x9F) || (n >= 0xFDD0 && n <= 0xFDEF) ||
               ((n & 0xFFFE) == 0xFFFE && n <= 0x10FFFF);
    }
    tok::u32string unescape_(const tok::u32string& s) const {
        tok::u32string o; size_t i = 0, N = s.size();
        auto isdig = [](uint32_t c) { return c >= '0' && c <= '9'; };
        auto ishex = [&](uint32_t c) { return isdig(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); };
        while (i < N) {
            if (s[i] != '&') { o.push_back(s[i++]); continue; }
            size_t j = i + 1;
            if (j < N && s[j] == '#') {
                bool hex = j + 1 < N && (s[j + 1] == 'x' || s[j + 1] == 'X') && j + 2 < N && ishex(s[j + 2]);
                size_t k = hex ? j + 2 : j + 1;
                if (!hex && !(k < N && isdig(s[k]))) { o.push_back('&'); i++; continue; }
                uint64_t num = 0; bool big = false;
                while (k < N && (hex ? ishex(s[k]) : isdig(s[k]))) {
                    uint32_t c = s[k]; uint32_t d = isdig(c) ? c - '0' : (c | 32) - 'a' + 10;
                    num = num * (hex ? 16 : 10) + d; if (num > 0x10FFFF) { big = true; num = 0x110000; }
                    k++;
                }
                if (k < N && s[k] == ';') k++;
                // Python の _replace_charref と同じ順: 置き換え表 → サロゲート・範囲外 → 使えない符号位置（消す）→ そのまま
                uint32_t n = (uint32_t)num;
                if (!big && (n == 0 || n == 0x0D || (n >= 0x80 && n <= 0x9F))) o.push_back(invalid_charref_(n));
                else if (big || (n >= 0xD800 && n <= 0xDFFF) || n > 0x10FFFF) o.push_back(0xFFFD);
                else if (!invalid_codepoint_(n)) o.push_back(n);
                i = k; continue;
            }
            // 名前: 区切り以外を 32 文字まで、続く ; は含める
            size_t k = j;
            while (k < N && k - j < 32 && s[k] != '\t' && s[k] != '\n' && s[k] != '\f' && s[k] != ' ' && s[k] != '<' && s[k] != '&' && s[k] != '#' && s[k] != ';') k++;
            if (k == j) { o.push_back('&'); i++; continue; }
            if (k < N && s[k] == ';') k++;
            tok::u32string name(s.begin() + j, s.begin() + k);
            auto it = html5_.find(key_(name));
            if (it != html5_.end()) { o.insert(o.end(), it->second.begin(), it->second.end()); i = k; continue; }
            bool done = false;
            for (size_t x = name.size() - 1; x >= 2 && x < name.size(); x--) {   // いちばん長い前方一致（Python と同じく 2 文字まで）
                auto jt = html5_.find(key_(tok::u32string(name.begin(), name.begin() + x)));
                if (jt != html5_.end()) { o.insert(o.end(), jt->second.begin(), jt->second.end()); o.insert(o.end(), name.begin() + x, name.end()); done = true; break; }
            }
            if (!done) { o.push_back('&'); o.insert(o.end(), name.begin(), name.end()); }
            i = k;
        }
        return o;
    }

    // Cased（Lu・Ll・Lt と、Other_Lowercase / Other_Uppercase のおもなもの）
    static bool cased_(uint32_t c) {
        auto k = tok::category(c);
        if (k == tok::ucd::Lu || k == tok::ucd::Ll || k == tok::ucd::Lt) return true;
        return c == 0xAA || c == 0xBA || (c >= 0x2B0 && c <= 0x2B8) || c == 0x2C0 || c == 0x2C1 || (c >= 0x2E0 && c <= 0x2E4) ||
               c == 0x345 || c == 0x37A || (c >= 0x1D2C && c <= 0x1D6A) || c == 0x1D78 || (c >= 0x1D9B && c <= 0x1DBF) ||
               c == 0x2071 || c == 0x207F || (c >= 0x2090 && c <= 0x209C) || (c >= 0x2160 && c <= 0x217F) || (c >= 0x24B6 && c <= 0x24E9);
    }
    // Case_Ignorable（Mn・Me・Cf・Lm・Sk と、単語の中の区切り MidLetter・MidNumLet・Single_Quote）
    static bool case_ignorable_(uint32_t c) {
        auto k = tok::category(c);
        if (k == tok::ucd::Mn || k == tok::ucd::Me || k == tok::ucd::Cf || k == tok::ucd::Lm || k == tok::ucd::Sk) return true;
        return c == 0x27 || c == 0x2E || c == 0x3A || c == 0xB7 || c == 0x387 || c == 0x55F || c == 0x5F4 || c == 0x2018 || c == 0x2019 ||
               c == 0x2024 || c == 0x2027 || c == 0xFE13 || c == 0xFE52 || c == 0xFE55 || c == 0xFF07 || c == 0xFF0E || c == 0xFF1A;
    }
    // Python の str.lower（1 文字ずつの変換＋Final_Sigma: 前に Cased、後ろに Cased がない Σ は ς。間の Case_Ignorable は飛ばす）
    static tok::u32string lower_(const tok::u32string& s) {
        tok::u32string o;
        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] == 0x03A3) {
                bool before = false, after = false;
                for (size_t j = i; j-- > 0;) { if (case_ignorable_(s[j])) continue; before = cased_(s[j]); break; }
                for (size_t j = i + 1; j < s.size(); j++) { if (case_ignorable_(s[j])) continue; after = cased_(s[j]); break; }
                o.push_back(before && !after ? 0x03C2 : 0x03C3); continue;
            }
            tok::append_lower(o, s[i]);
        }
        return o;
    }

    // 区切り: '<start_of_text>|<end_of_text>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+' を同じ順で
    static std::vector<tok::u32string> pieces_(const tok::u32string& t) {
        static const char* lits[] = {"<start_of_text>", "<end_of_text>", "'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
        auto L = [](uint32_t c) { return tok::is_letter(tok::category(c)); };
        auto Nn = [](uint32_t c) { return tok::is_number(tok::category(c)); };
        std::vector<tok::u32string> out; size_t i = 0, n = t.size();
        while (i < n) {
            bool hit = false;
            for (const char* l : lits) {
                size_t m = std::strlen(l);
                if (i + m <= n && std::equal(l, l + m, t.begin() + i, [](char a, uint32_t b) { return (uint32_t)(unsigned char)a == b; })) {
                    out.emplace_back(t.begin() + i, t.begin() + i + m); i += m; hit = true; break;
                }
            }
            if (hit) continue;
            if (L(t[i])) { size_t j = i + 1; while (j < n && L(t[j])) j++; out.emplace_back(t.begin() + i, t.begin() + j); i = j; }
            else if (Nn(t[i])) { out.emplace_back(t.begin() + i, t.begin() + i + 1); i++; }
            else if (py_space(t[i])) i++;
            else { size_t j = i + 1; while (j < n && !py_space(t[j]) && !L(t[j]) && !Nn(t[j])) j++; out.emplace_back(t.begin() + i, t.begin() + j); i = j; }
        }
        return out;
    }

    std::vector<std::string> bpe_(const std::string& token) const {
        auto c = cache_.find(token);
        if (c != cache_.end()) return c->second;
        std::vector<std::string> word;
        if (token == "<start_of_text>" || token == "<end_of_text>") word = {token};
        else {
            tok::u32string cps = tok::decode_utf8(token);
            for (size_t k = 0; k < cps.size(); k++) { std::string s; tok::append_utf8(s, cps[k]); word.push_back(s); }
            word.back() += "</w>";
            while (word.size() > 1) {
                int best = -1; size_t bi = 0;
                for (size_t k = 0; k + 1 < word.size(); k++) {
                    auto it = ranks_.find(word[k] + " " + word[k + 1]);
                    if (it != ranks_.end() && (best < 0 || it->second < best)) { best = it->second; bi = k; }
                }
                if (best < 0) break;
                std::string a = word[bi], b = word[bi + 1];
                std::vector<std::string> nw;
                for (size_t k = 0; k < word.size();) {
                    if (k + 1 < word.size() && word[k] == a && word[k + 1] == b) { nw.push_back(a + b); k += 2; }
                    else nw.push_back(word[k++]);
                }
                word.swap(nw);
            }
        }
        cache_[token] = word;
        return word;
    }
};

// ---------------------------------------------------------------- テキストの Transformer
// ids: TextTokenizer::encode の出力 → 正規化前の 512 次元。因果マスクなので終了の印より後ろは計算しない
inline std::vector<float> encode_text(const Weights& w, std::vector<int> ids) {
    const int D = 512, H = 8, HD = 64;
    size_t e = std::max_element(ids.begin(), ids.end()) - ids.begin();
    ids.resize(e + 1); const int N = (int)ids.size();
    const Tensor& te = w.at("token_embedding.weight"); const auto& pe = w.at("positional_embedding").f;
    std::vector<float> t((size_t)N * D), h((size_t)N * D);
    for (int i = 0; i < N; i++)
        for (int d = 0; d < D; d++) {
            float v = te.quant ? te.q[(size_t)d * te.shape[0] + ids[i]] * te.scale[ids[i]] : te.f[(size_t)ids[i] * D + d];
            t[(size_t)i * D + d] = v + pe[(size_t)i * D + d];
        }
    std::vector<float> qkv((size_t)N * 3 * D), att((size_t)N * D), tmp((size_t)N * D), mlp((size_t)N * 4 * D), sc(N);
    for (int L = 0; L < 12; L++) {
        std::string p = "transformer.resblocks." + std::to_string(L) + ".";
        layernorm_(t.data(), N, D, w.at(p + "ln_1.weight"), w.at(p + "ln_1.bias"), h.data());
        linear_(h.data(), N, D, w.at(p + "attn.in_proj_weight"), &w.at(p + "attn.in_proj_bias"), qkv.data());
        const float s = 1.0f / std::sqrt((float)HD);
        for (int hh = 0; hh < H; hh++)
            for (int i = 0; i < N; i++) {
                const float* q = &qkv[(size_t)i * 3 * D + hh * HD];
                float mx = -1e30f;
                for (int j = 0; j <= i; j++) {          // 因果マスク: 自分より後ろは見ない
                    const float* k = &qkv[(size_t)j * 3 * D + D + hh * HD];
                    float a = 0; for (int d = 0; d < HD; d++) a += q[d] * k[d];
                    sc[j] = a * s; mx = std::max(mx, sc[j]);
                }
                float sum = 0; for (int j = 0; j <= i; j++) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                float* o = &att[(size_t)i * D + hh * HD];
                for (int d = 0; d < HD; d++) o[d] = 0;
                for (int j = 0; j <= i; j++) {
                    const float* v = &qkv[(size_t)j * 3 * D + 2 * D + hh * HD];
                    float a = sc[j] / sum;
                    for (int d = 0; d < HD; d++) o[d] += a * v[d];
                }
            }
        linear_(att.data(), N, D, w.at(p + "attn.out_proj.weight"), &w.at(p + "attn.out_proj.bias"), tmp.data());
        for (size_t i = 0; i < t.size(); i++) t[i] += tmp[i];
        layernorm_(t.data(), N, D, w.at(p + "ln_2.weight"), w.at(p + "ln_2.bias"), h.data());
        linear_(h.data(), N, D, w.at(p + "mlp.c_fc.weight"), &w.at(p + "mlp.c_fc.bias"), mlp.data());
        for (auto& v : mlp) v = v / (1.0f + std::exp(-1.702f * v));
        linear_(mlp.data(), N, 4 * D, w.at(p + "mlp.c_proj.weight"), &w.at(p + "mlp.c_proj.bias"), tmp.data());
        for (size_t i = 0; i < t.size(); i++) t[i] += tmp[i];
    }
    std::vector<float> c(D);
    layernorm_(&t[(size_t)e * D], 1, D, w.at("ln_final.weight"), w.at("ln_final.bias"), c.data());
    const auto& pr = w.at("text_projection"); const int E = (int)pr.shape[1];
    std::vector<float> f(E, 0.0f);
    for (int i = 0; i < D; i++) for (int k = 0; k < E; k++) f[k] += c[i] * pr.f[(size_t)i * E + k];
    return f;
}

// 言葉のリスト → それぞれ正規化して平均し、もう一度正規化した 1 本（tools/make_text.py と同じ作り方）
inline std::vector<double> embed(const Weights& w, const TextTokenizer& tk, const std::vector<std::string>& prompts) {
    std::vector<double> acc(512, 0.0);
    for (const auto& p : prompts) {
        auto f = encode_text(w, tk.encode(p));
        double n = 0; for (float v : f) n += (double)v * v; n = std::sqrt(n);
        for (int i = 0; i < 512; i++) acc[i] += f[i] / n;
    }
    double n = 0; for (double v : acc) n += v * v; n = std::sqrt(n);
    for (auto& v : acc) v /= n;
    return acc;
}

}  // namespace clipvit
