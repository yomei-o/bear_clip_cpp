// tiktoken.hpp - OpenAI tiktoken (cl100k_base, o200k_base, or any .tiktoken BPE file)
// in header-only C++17. Output is token-for-token identical to the Python package.
//
//   auto enc = tok::Tiktoken::o200k_base("o200k_base.tiktoken");
//   std::vector<int> ids = enc.encode("hello world");
//   std::string text = enc.decode(ids);
#pragma once

#include "tok_regex.hpp"

#include <climits>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tok {

namespace detail {
inline std::string base64_decode(const std::string& in) {
    static int8_t t[256];
    static bool init = [] {
        for (auto& x : t) x = -1;
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[(unsigned char)a[i]] = (int8_t)i;
        return true;
    }();
    (void)init;
    std::string out;
    uint32_t buf = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == '=') break;
        if (t[c] < 0) continue;
        buf = (buf << 6) | (uint32_t)t[c];
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += (char)((buf >> bits) & 0xFF);
        }
    }
    return out;
}

inline std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
}  // namespace detail

class Tiktoken {
public:
    // ranks: "<base64 token> <rank>" lines (the .tiktoken format)
    Tiktoken(const std::string& tiktoken_file_contents, const std::string& pattern,
             std::map<std::string, int> special_tokens)
        : regex_(pattern), special_(std::move(special_tokens)) {
        std::istringstream in(tiktoken_file_contents);
        std::string b64;
        long long rank;
        while (in >> b64 >> rank) {
            std::string bytes = detail::base64_decode(b64);
            encoder_[bytes] = (int)rank;
            if ((size_t)rank >= decoder_.size()) decoder_.resize((size_t)rank + 1);
            decoder_[(size_t)rank] = bytes;
        }
        for (auto& [s, id] : special_) {
            special_cp_.push_back({decode_utf8(s), id});
            if ((size_t)id >= decoder_.size()) decoder_.resize((size_t)id + 1);
            decoder_[(size_t)id] = s;
        }
    }

    static Tiktoken from_file(const std::string& path, const std::string& pattern, std::map<std::string, int> special) {
        return Tiktoken(detail::read_file(path), pattern, std::move(special));
    }

    static const char* cl100k_pattern() {
        return "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}++|\\p{N}{1,3}+| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*+|\\s++$|"
               "\\s*[\\r\\n]|\\s+(?!\\S)|\\s";
    }
    static const char* o200k_pattern() {
        return "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
               "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
               "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    }
    static Tiktoken cl100k_base(const std::string& path) {
        return from_file(path, cl100k_pattern(),
                         {{"<|endoftext|>", 100257}, {"<|fim_prefix|>", 100258}, {"<|fim_middle|>", 100259},
                          {"<|fim_suffix|>", 100260}, {"<|endofprompt|>", 100276}});
    }
    static Tiktoken o200k_base(const std::string& path) {
        return from_file(path, o200k_pattern(), {{"<|endoftext|>", 199999}, {"<|endofprompt|>", 200018}});
    }

    // Like Python's encode_ordinary: special tokens are treated as plain text.
    std::vector<int> encode_ordinary(const std::string& text) const {
        std::vector<int> out;
        encode_segment(decode_utf8(text), out);
        return out;
    }

    // Like Python's encode(text, allowed_special=...). Special tokens in `allowed` (or all,
    // with all_special) become their ids; any other special token found in the text throws,
    // as Python's disallowed_special="all" does.
    std::vector<int> encode(const std::string& text, const std::set<std::string>& allowed = {},
                            bool all_special = false) const {
        u32string s = decode_utf8(text);
        std::vector<int> out;
        size_t start = 0;
        while (true) {
            size_t at = s.size(), len = 0;
            int id = -1;
            for (size_t i = start; i < s.size() && id < 0; ++i) {
                for (auto& [sp, sid] : special_cp_) {
                    if (sp.size() > len && i + sp.size() <= s.size() && std::equal(sp.begin(), sp.end(), s.begin() + (long)i)) {
                        at = i, len = sp.size(), id = sid;
                    }
                }
                if (id >= 0) {
                    std::string name = to_utf8(s.data() + at, len);
                    if (!all_special && !allowed.count(name))
                        throw std::runtime_error("disallowed special token in text: " + name);
                }
            }
            encode_segment(u32string(s.begin() + (long)start, s.begin() + (long)at), out);
            if (id < 0) break;
            out.push_back(id);
            start = at + len;
        }
        return out;
    }

    std::string decode_bytes(const std::vector<int>& ids) const {
        std::string out;
        for (int id : ids) {
            if (id < 0 || (size_t)id >= decoder_.size()) throw std::runtime_error("invalid token id " + std::to_string(id));
            out += decoder_[(size_t)id];
        }
        return out;
    }
    // Like Python's decode (errors="replace").
    std::string decode(const std::vector<int>& ids) const { return utf8_lossy(decode_bytes(ids)); }

    size_t n_vocab() const { return decoder_.size(); }
    const std::map<std::string, int>& special_tokens() const { return special_; }

private:
    void encode_segment(const u32string& seg, std::vector<int>& out) const {
        for (auto [a, b] : regex_.find_all(seg)) {
            std::string piece = to_utf8(seg.data() + a, b - a);
            auto it = encoder_.find(piece);
            if (it != encoder_.end()) {
                out.push_back(it->second);
                continue;
            }
            byte_pair_encode(piece, out);
        }
    }

    int rank_of(const std::string& p, size_t a, size_t b) const {
        auto it = encoder_.find(p.substr(a, b - a));
        return it == encoder_.end() ? INT_MAX : it->second;
    }

    // tiktoken's _byte_pair_merge: repeatedly merge the adjacent pair whose concatenation
    // has the lowest rank (leftmost on ties).
    void byte_pair_encode(const std::string& piece, std::vector<int>& out) const {
        if (piece.size() == 1) {
            out.push_back(encoder_.at(piece));
            return;
        }
        std::vector<std::pair<size_t, int>> parts;  // (start, rank of merging with the next part)
        parts.reserve(piece.size() + 1);
        for (size_t i = 0; i + 1 < piece.size(); ++i) parts.push_back({i, rank_of(piece, i, i + 2)});
        parts.push_back({piece.size() - 1, INT_MAX});
        parts.push_back({piece.size(), INT_MAX});
        auto get_rank = [&](size_t i) {
            return i + 3 < parts.size() ? rank_of(piece, parts[i].first, parts[i + 3].first) : INT_MAX;
        };
        while (true) {
            int best = INT_MAX;
            size_t bi = 0;
            for (size_t i = 0; i + 1 < parts.size(); ++i)
                if (parts[i].second < best) best = parts[i].second, bi = i;
            if (best == INT_MAX) break;
            if (bi > 0) parts[bi - 1].second = get_rank(bi - 1);
            parts[bi].second = get_rank(bi);
            parts.erase(parts.begin() + (long)bi + 1);
        }
        for (size_t i = 0; i + 1 < parts.size(); ++i)
            out.push_back(encoder_.at(piece.substr(parts[i].first, parts[i + 1].first - parts[i].first)));
    }

    Regex regex_;
    std::unordered_map<std::string, int> encoder_;
    std::vector<std::string> decoder_;
    std::map<std::string, int> special_;
    std::vector<std::pair<u32string, int>> special_cp_;
};

}  // namespace tok
