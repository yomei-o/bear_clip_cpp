// tokenizers.hpp - Hugging Face `tokenizers` (tokenizer.json) in header-only C++17.
//
//   auto tk = tok::hf::Tokenizer::from_file("tokenizer.json");
//   tok::hf::Encoding e = tk.encode("Hello world", /*add_special_tokens=*/true);
//   std::string text = tk.decode(e.ids, /*skip_special_tokens=*/true);
//
// Pipeline as in the Rust library: added tokens -> normalizer -> pre-tokenizer -> model
// -> post-processor; decode: ids -> tokens -> decoder.
#pragma once

#include "json.hpp"
#include "tiktoken.hpp"  // read_file, base64
#include "tok_regex.hpp"

#include <climits>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tok {
namespace hf {

using json = nlohmann::json;

struct Encoding {
    std::vector<int> ids;
    std::vector<std::string> tokens;
    std::vector<int> type_ids;
    std::vector<int> special_tokens_mask;
};

namespace detail {

// GPT-2's byte <-> printable char table.
struct ByteMap {
    uint32_t b2c[256];
    std::unordered_map<uint32_t, uint8_t> c2b;
    ByteMap() {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        bool in[256] = {};
        for (int b : bs) in[b] = true, b2c[b] = (uint32_t)b;
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b)
            if (!in[b]) b2c[b] = 256 + n++;
        for (int b = 0; b < 256; ++b) c2b[b2c[b]] = (uint8_t)b;
    }
    static const ByteMap& get() {
        static ByteMap m;
        return m;
    }
};

inline u32string bytes_to_chars(const u32string& s) {
    std::string utf8 = to_utf8(s);
    u32string out;
    out.reserve(utf8.size());
    for (unsigned char c : utf8) out.push_back(ByteMap::get().b2c[c]);
    return out;
}

inline bool is_bert_punc(uint32_t c) {
    if (c < 128) return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
    return legacy8_punctuation(c);
}

inline bool is_chinese_char(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) ||
           (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B920 && c <= 0x2CEAF) ||
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

inline u32string lowercase(const u32string& s) {
    u32string out;
    out.reserve(s.size());
    for (uint32_t c : s) append_lower(out, c);
    return out;
}

// ---- splitting (NormalizedString::split) ----
enum class Behavior { Removed, Isolated, MergedWithPrevious, MergedWithNext, Contiguous };

inline Behavior parse_behavior(const std::string& b) {
    if (b == "Removed") return Behavior::Removed;
    if (b == "Isolated") return Behavior::Isolated;
    if (b == "MergedWithPrevious") return Behavior::MergedWithPrevious;
    if (b == "MergedWithNext") return Behavior::MergedWithNext;
    if (b == "Contiguous") return Behavior::Contiguous;
    throw std::runtime_error("unknown split behavior " + b);
}

using Span = std::pair<std::pair<size_t, size_t>, bool>;  // ((start, end), is_match)

// matches -> pieces covering the whole string
inline std::vector<Span> cover(const std::vector<std::pair<size_t, size_t>>& m, size_t n) {
    std::vector<Span> out;
    size_t prev = 0;
    for (auto [a, b] : m) {
        if (prev < a) out.push_back({{prev, a}, false});
        out.push_back({{a, b}, true});
        prev = b;
    }
    if (prev < n) out.push_back({{prev, n}, false});
    if (out.empty()) out.push_back({{0, n}, false});
    return out;
}

inline std::vector<u32string> split_spans(const u32string& s, std::vector<Span> m, Behavior b) {
    std::vector<std::pair<std::pair<size_t, size_t>, bool>> pieces;  // (offsets, remove)
    switch (b) {
        case Behavior::Isolated:
            for (auto& x : m) pieces.push_back({x.first, false});
            break;
        case Behavior::Removed:
            for (auto& x : m) pieces.push_back({x.first, x.second});
            break;
        case Behavior::MergedWithPrevious: {
            bool prev = false;
            for (auto& [o, is_match] : m) {
                if (is_match && !prev && !pieces.empty()) pieces.back().first.second = o.second;
                else pieces.push_back({o, false});
                prev = is_match;
            }
            break;
        }
        case Behavior::MergedWithNext: {
            bool prev = false;
            for (auto it = m.rbegin(); it != m.rend(); ++it) {
                auto& [o, is_match] = *it;
                if (is_match && !prev && !pieces.empty()) pieces.back().first.first = o.first;
                else pieces.push_back({o, false});
                prev = is_match;
            }
            std::reverse(pieces.begin(), pieces.end());
            break;
        }
        case Behavior::Contiguous: {
            bool prev = false;
            for (auto& [o, is_match] : m) {
                if (is_match == prev && !pieces.empty()) pieces.back().first.second = o.second;
                else pieces.push_back({o, false});
                prev = is_match;
            }
            break;
        }
    }
    std::vector<u32string> out;
    for (auto& [o, remove] : pieces)
        if (!remove && o.second > o.first) out.emplace_back(s.begin() + (long)o.first, s.begin() + (long)o.second);
    return out;
}

template <class Pred>
std::vector<std::pair<size_t, size_t>> char_matches(const u32string& s, Pred pred) {
    std::vector<std::pair<size_t, size_t>> m;
    for (size_t i = 0; i < s.size(); ++i)
        if (pred(s[i])) m.push_back({i, i + 1});
    return m;
}

inline std::vector<std::pair<size_t, size_t>> literal_matches(const u32string& s, const u32string& lit) {
    std::vector<std::pair<size_t, size_t>> m;
    if (lit.empty()) return m;
    for (size_t i = 0; i + lit.size() <= s.size();) {
        if (std::equal(lit.begin(), lit.end(), s.begin() + (long)i)) {
            m.push_back({i, i + lit.size()});
            i += lit.size();
        } else {
            ++i;
        }
    }
    return m;
}

// A Split / Replace pattern: {"String": "..."} or {"Regex": "..."}.
struct Pattern {
    u32string literal;
    std::shared_ptr<Regex> regex;
    explicit Pattern(const json& j) {
        if (j.is_string()) literal = decode_utf8(j.get<std::string>());
        else if (j.contains("String")) literal = decode_utf8(j["String"].get<std::string>());
        else if (j.contains("Regex")) regex = std::make_shared<Regex>(j["Regex"].get<std::string>());
        else throw std::runtime_error("bad pattern");
    }
    std::vector<std::pair<size_t, size_t>> find(const u32string& s) const {
        return regex ? regex->find_all(s) : literal_matches(s, literal);
    }
};

// ---- sentencepiece "Precompiled" normalizer (darts-clone double array + strings) ----
struct Precompiled {
    std::vector<uint32_t> trie;
    std::string normalized;
    explicit Precompiled(const std::string& b64) {
        std::string bytes = tok::detail::base64_decode(b64);
        if (bytes.size() < 4) throw std::runtime_error("bad precompiled_charsmap");
        uint32_t trie_size = (uint8_t)bytes[0] | ((uint8_t)bytes[1] << 8) | ((uint8_t)bytes[2] << 16) | ((uint32_t)(uint8_t)bytes[3] << 24);
        for (size_t i = 0; i < trie_size / 4; ++i) {
            const unsigned char* p = (const unsigned char*)bytes.data() + 4 + i * 4;
            trie.push_back(p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24));
        }
        normalized = bytes.substr(4 + trie_size);
    }
    static bool has_leaf(uint32_t u) { return (u >> 8) & 1; }
    static uint32_t value(uint32_t u) { return u & ((1u << 31) - 1); }
    static uint32_t label(uint32_t u) { return u & ((1u << 31) | 0xFF); }
    static size_t offset(uint32_t u) { return (size_t)((u >> 10) << ((u & (1u << 9)) >> 6)); }

    // spm_precompiled::transform: the replacement of the *shortest* key that is a prefix.
    bool transform(const std::string& chunk, std::string& out) const {
        size_t node = 0;
        uint32_t unit = trie[node];
        node ^= offset(unit);
        for (unsigned char c : chunk) {
            if (c == 0) break;
            node ^= c;
            unit = trie[node];
            if (label(unit) != c) return false;
            node ^= offset(unit);
            if (has_leaf(unit)) {
                size_t idx = value(trie[node]);
                size_t end = normalized.find('\0', idx);
                out = normalized.substr(idx, end == std::string::npos ? std::string::npos : end - idx);
                return true;
            }
        }
        return false;
    }

    u32string apply(const u32string& s) const {
        std::string out;
        std::vector<size_t> g = grapheme_bounds(s);
        for (size_t k = 0; k + 1 < g.size(); ++k) {
            std::string gr = to_utf8(s.data() + g[k], g[k + 1] - g[k]);
            std::string rep;
            if (gr.size() < 6 && transform(gr, rep)) {
                out += rep;
                continue;
            }
            for (size_t i = g[k]; i < g[k + 1]; ++i) {
                std::string ch;
                append_utf8(ch, s[i]);
                out += transform(ch, rep) ? rep : ch;
            }
        }
        return decode_utf8(out);
    }
};

}  // namespace detail

// =====================================================================================
class Tokenizer {
public:
    static Tokenizer from_file(const std::string& path) { return Tokenizer(json::parse(tok::detail::read_file(path))); }
    static Tokenizer from_json(const std::string& text) { return Tokenizer(json::parse(text)); }

    explicit Tokenizer(const json& j) {
        load_model(j.at("model"));
        if (j.contains("added_tokens"))
            for (auto& a : j["added_tokens"]) {
                Added t;
                t.id = a.at("id").get<int>();
                t.content = decode_utf8(a.at("content").get<std::string>());
                t.special = a.value("special", false);
                t.single_word = a.value("single_word", false);
                t.lstrip = a.value("lstrip", false);
                t.rstrip = a.value("rstrip", false);
                t.normalized = a.value("normalized", !t.special);
                added_.push_back(t);
                std::string s = a["content"].get<std::string>();
                added_by_id_[t.id] = s;
                added_by_content_[s] = t.id;
                if (t.special) special_ids_.insert(t.id);
            }
        if (j.contains("normalizer") && !j["normalizer"].is_null()) normalizer_ = make_normalizer(j["normalizer"]);
        if (j.contains("pre_tokenizer") && !j["pre_tokenizer"].is_null()) pre_ = make_pre(j["pre_tokenizer"]);
        if (j.contains("post_processor") && !j["post_processor"].is_null()) post_ = j["post_processor"];
        if (j.contains("decoder") && !j["decoder"].is_null()) decoder_ = make_decoder(j["decoder"]);
    }

    Encoding encode(const std::string& text, bool add_special_tokens = true) const {
        Encoding e;
        encode_into(text, e);
        e.type_ids.assign(e.ids.size(), 0);
        e.special_tokens_mask.assign(e.ids.size(), 0);
        if (add_special_tokens && !post_.is_null()) post_process(post_, e);
        return e;
    }

    std::string decode(const std::vector<int>& ids, bool skip_special_tokens = true) const {
        std::vector<std::string> toks;
        for (int id : ids) {
            if (skip_special_tokens && special_ids_.count(id)) continue;
            auto it = added_by_id_.find(id);
            if (it != added_by_id_.end()) toks.push_back(it->second);
            else if (id >= 0 && (size_t)id < id_to_token_.size() && !id_to_token_[(size_t)id].empty()) toks.push_back(id_to_token_[(size_t)id]);
        }
        if (decoder_) toks = decoder_(toks);
        else {
            std::string s;
            for (size_t i = 0; i < toks.size(); ++i) s += (i ? " " : "") + toks[i];
            return s;
        }
        std::string s;
        for (auto& t : toks) s += t;
        return s;
    }

    int token_to_id(const std::string& t) const {
        auto a = added_by_content_.find(t);
        if (a != added_by_content_.end()) return a->second;
        auto it = vocab_.find(t);
        return it == vocab_.end() ? -1 : it->second;
    }
    std::string id_to_token(int id) const {
        auto a = added_by_id_.find(id);
        if (a != added_by_id_.end()) return a->second;
        return id >= 0 && (size_t)id < id_to_token_.size() ? id_to_token_[(size_t)id] : std::string();
    }
    size_t vocab_size() const {
        size_t n = id_to_token_.size();
        for (auto& [id, s] : added_by_id_) n = std::max(n, (size_t)id + 1);
        return n;
    }

private:
    // ------------------------------------------------------------------ model
    enum class ModelType { BPE, WordPiece, Unigram, WordLevel };
    ModelType type_ = ModelType::BPE;
    std::unordered_map<std::string, int> vocab_;
    std::vector<std::string> id_to_token_;
    // BPE
    std::unordered_map<uint64_t, std::pair<int, int>> merges_;  // (a, b) -> (rank, new id)
    std::string cont_prefix_, eow_suffix_, unk_token_;
    bool fuse_unk_ = false, byte_fallback_ = false, ignore_merges_ = false;
    struct Cache {
        std::mutex m;
        std::unordered_map<std::string, std::vector<int>> map;
    };
    std::shared_ptr<Cache> cache_ = std::make_shared<Cache>();  // shared so Tokenizer stays copyable
    // WordPiece
    size_t max_chars_ = 100;
    // Unigram
    std::vector<double> scores_;
    int unk_id_ = -1;
    double min_score_ = 0;
    size_t max_piece_bytes_ = 0;

    void set_token(const std::string& t, int id) {
        vocab_[t] = id;
        if ((size_t)id >= id_to_token_.size()) id_to_token_.resize((size_t)id + 1);
        id_to_token_[(size_t)id] = t;
    }

    void load_model(const json& m) {
        std::string t = m.value("type", "");
        if (t.empty()) {  // older files omit the type
            if (m.contains("merges")) t = "BPE";
            else if (m.contains("continuing_subword_prefix") && m.contains("max_input_chars_per_word")) t = "WordPiece";
            else if (m.contains("unk_id") || (m.contains("vocab") && m["vocab"].is_array())) t = "Unigram";
            else t = "WordLevel";
        }
        auto str = [&](const char* k) { return m.contains(k) && m[k].is_string() ? m[k].get<std::string>() : std::string(); };
        if (t == "BPE") {
            type_ = ModelType::BPE;
            for (auto& [k, v] : m.at("vocab").items()) set_token(k, v.get<int>());
            cont_prefix_ = str("continuing_subword_prefix");
            eow_suffix_ = str("end_of_word_suffix");
            unk_token_ = str("unk_token");
            fuse_unk_ = m.value("fuse_unk", false);
            byte_fallback_ = m.value("byte_fallback", false);
            ignore_merges_ = m.value("ignore_merges", false);
            int rank = 0;
            for (auto& mg : m.at("merges")) {
                std::string a, b;
                if (mg.is_string()) {
                    std::string s = mg.get<std::string>();
                    size_t sp = s.find(' ');
                    if (sp == std::string::npos) throw std::runtime_error("bad merge " + s);
                    a = s.substr(0, sp), b = s.substr(sp + 1);
                } else {
                    a = mg.at(0).get<std::string>(), b = mg.at(1).get<std::string>();
                }
                auto ia = vocab_.find(a), ib = vocab_.find(b);
                std::string merged = a + b.substr(std::min(cont_prefix_.size(), b.size()));
                auto im = vocab_.find(merged);
                if (ia == vocab_.end() || ib == vocab_.end() || im == vocab_.end())
                    throw std::runtime_error("merge refers to unknown token: " + a + " " + b);
                merges_.emplace(((uint64_t)(uint32_t)ia->second << 32) | (uint32_t)ib->second, std::make_pair(rank, im->second));
                ++rank;
            }
        } else if (t == "WordPiece") {
            type_ = ModelType::WordPiece;
            for (auto& [k, v] : m.at("vocab").items()) set_token(k, v.get<int>());
            unk_token_ = str("unk_token");
            cont_prefix_ = m.value("continuing_subword_prefix", std::string("##"));
            max_chars_ = m.value("max_input_chars_per_word", (size_t)100);
        } else if (t == "Unigram") {
            type_ = ModelType::Unigram;
            int id = 0;
            min_score_ = std::numeric_limits<double>::infinity();
            for (auto& p : m.at("vocab")) {
                std::string piece = p.at(0).get<std::string>();
                double sc = p.at(1).get<double>();
                set_token(piece, id++);
                scores_.push_back(sc);
                min_score_ = std::min(min_score_, sc);
                max_piece_bytes_ = std::max(max_piece_bytes_, piece.size());
            }
            unk_id_ = m.contains("unk_id") && !m["unk_id"].is_null() ? m["unk_id"].get<int>() : -1;
            byte_fallback_ = m.value("byte_fallback", false);
        } else if (t == "WordLevel") {
            type_ = ModelType::WordLevel;
            for (auto& [k, v] : m.at("vocab").items()) set_token(k, v.get<int>());
            unk_token_ = str("unk_token");
        } else {
            throw std::runtime_error("unsupported model type " + t);
        }
    }

    int vocab_id(const std::string& s) const {
        auto it = vocab_.find(s);
        return it == vocab_.end() ? -1 : it->second;
    }

    void bpe(const std::string& word, std::vector<int>& out) const {
        if (word.empty()) return;
        if (ignore_merges_) {
            int id = vocab_id(word);
            if (id >= 0) {
                out.push_back(id);
                return;
            }
        }
        {
            std::lock_guard<std::mutex> lk(cache_->m);
            auto it = cache_->map.find(word);
            if (it != cache_->map.end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
                return;
            }
        }
        std::vector<int> syms;
        int unk_id = unk_token_.empty() ? -1 : vocab_id(unk_token_);
        bool pending_unk = false;
        const unsigned char* p = (const unsigned char*)word.data();
        for (size_t i = 0; i < word.size();) {
            uint32_t cp;
            size_t l = utf8_valid_len(p, word.size(), i, &cp);
            if (!l) l = 1;
            std::string s = word.substr(i, l);
            bool first = i == 0, last = i + l == word.size();
            if (!first) s = cont_prefix_ + s;
            if (last) s += eow_suffix_;
            int id = vocab_id(s);
            if (id >= 0) {
                if (pending_unk) syms.push_back(unk_id), pending_unk = false;
                syms.push_back(id);
            } else {
                bool done = false;
                if (byte_fallback_) {
                    std::vector<int> bt;
                    for (size_t k = i; k < i + l; ++k) {
                        char buf[8];
                        std::snprintf(buf, sizeof buf, "<0x%02X>", (unsigned)p[k]);
                        int bid = vocab_id(buf);
                        if (bid < 0) {
                            bt.clear();
                            break;
                        }
                        bt.push_back(bid);
                    }
                    if (!bt.empty()) {
                        if (pending_unk) syms.push_back(unk_id), pending_unk = false;
                        syms.insert(syms.end(), bt.begin(), bt.end());
                        done = true;
                    }
                }
                if (!done && unk_id >= 0) {
                    if (pending_unk && !fuse_unk_) syms.push_back(unk_id);
                    pending_unk = true;
                }
            }
            i += l;
        }
        if (pending_unk) syms.push_back(unk_id);
        // merge the lowest-ranked adjacent pair, leftmost first, until none applies
        while (syms.size() > 1) {
            int best = INT_MAX, new_id = -1;
            size_t bi = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merges_.find(((uint64_t)(uint32_t)syms[i] << 32) | (uint32_t)syms[i + 1]);
                if (it != merges_.end() && it->second.first < best) best = it->second.first, new_id = it->second.second, bi = i;
            }
            if (new_id < 0) break;
            syms[bi] = new_id;
            syms.erase(syms.begin() + (long)bi + 1);
        }
        {
            std::lock_guard<std::mutex> lk(cache_->m);
            if (cache_->map.size() > 200000) cache_->map.clear();
            cache_->map[word] = syms;
        }
        out.insert(out.end(), syms.begin(), syms.end());
    }

    void wordpiece(const u32string& w, std::vector<int>& out) const {
        int unk = vocab_id(unk_token_);
        if (w.size() > max_chars_) {
            out.push_back(unk);
            return;
        }
        std::vector<int> sub;
        size_t start = 0;
        while (start < w.size()) {
            size_t end = w.size();
            int found = -1;
            while (start < end) {
                std::string s = to_utf8(w.data() + start, end - start);
                if (start > 0) s = cont_prefix_ + s;
                found = vocab_id(s);
                if (found >= 0) break;
                --end;
            }
            if (found < 0) {
                out.push_back(unk);
                return;
            }
            sub.push_back(found);
            start = end;
        }
        out.insert(out.end(), sub.begin(), sub.end());
    }

    void unigram(const std::string& s, std::vector<int>& out) const {
        if (s.empty()) return;
        struct Node {
            int id = -1;
            double score = 0;
            long start = -1;
        };
        const double unk_score = min_score_ - 10.0;
        std::vector<Node> best(s.size() + 1);
        best[0].start = 0;
        const unsigned char* p = (const unsigned char*)s.data();
        size_t i = 0;
        while (i < s.size()) {
            uint32_t cp;
            size_t mblen = utf8_valid_len(p, s.size(), i, &cp);
            if (!mblen) mblen = 1;
            double here = best[i].score;
            bool single = false;
            for (size_t len = 1; len <= max_piece_bytes_ && i + len <= s.size(); ++len) {
                auto it = vocab_.find(s.substr(i, len));
                if (it == vocab_.end()) continue;
                double cand = scores_[(size_t)it->second] + here;
                Node& t = best[i + len];
                if (t.start < 0 || cand > t.score) t.score = cand, t.start = (long)i, t.id = it->second;
                if (len == mblen) single = true;
            }
            if (!single) {
                Node& t = best[i + mblen];
                double cand = unk_score + here;
                if (t.start < 0 || cand > t.score) t.score = cand, t.start = (long)i, t.id = unk_id_;
            }
            i += mblen;
        }
        // backtrack; consecutive unknowns are fused into one token
        std::vector<std::pair<int, std::string>> rev;
        size_t end = s.size();
        std::string unk_buf;
        while (end > 0) {
            const Node& n = best[end];
            std::string piece = s.substr((size_t)n.start, end - (size_t)n.start);
            if (n.id == unk_id_) {
                unk_buf = piece + unk_buf;
            } else {
                if (!unk_buf.empty()) rev.push_back({unk_id_, unk_buf}), unk_buf.clear();
                rev.push_back({n.id, piece});
            }
            end = (size_t)n.start;
        }
        if (!unk_buf.empty()) rev.push_back({unk_id_, unk_buf});
        for (auto it = rev.rbegin(); it != rev.rend(); ++it) {
            int id = vocab_id(it->second);
            if (id < 0) {
                if (byte_fallback_) {
                    for (unsigned char c : it->second) {
                        char buf[8];
                        std::snprintf(buf, sizeof buf, "<0x%02X>", (unsigned)c);
                        out.push_back(vocab_id(buf));
                    }
                    continue;
                }
                id = unk_id_;
            }
            out.push_back(id);
        }
    }

    void model_tokenize(const u32string& w, std::vector<int>& out) const {
        switch (type_) {
            case ModelType::BPE: bpe(to_utf8(w), out); break;
            case ModelType::WordPiece: wordpiece(w, out); break;
            case ModelType::Unigram: unigram(to_utf8(w), out); break;
            case ModelType::WordLevel: {
                int id = vocab_id(to_utf8(w));
                out.push_back(id >= 0 ? id : vocab_id(unk_token_));
                break;
            }
        }
    }

    // ------------------------------------------------------------------ added tokens
    struct Added {
        int id;
        u32string content;
        bool special, single_word, lstrip, rstrip, normalized;
    };
    std::vector<Added> added_;
    std::unordered_map<int, std::string> added_by_id_;
    std::unordered_map<std::string, int> added_by_content_;
    std::set<int> special_ids_;

    struct Piece {
        u32string text;
        int id = -1;            // added token
        bool at_start = false;  // starts at offset 0 of the input (Metaspace "first")
    };

    static bool is_word_char(uint32_t c) {
        ucd::Cat k = category(c);
        return is_letter(k) || is_number(k) || is_mark(k) || c == '_';
    }

    // AddedVocabulary::split_with_indices (leftmost-longest matching)
    void split_added(std::vector<Piece>& pieces, bool normalized) const {
        std::vector<Piece> out;
        for (auto& pc : pieces) {
            if (pc.id >= 0) {
                out.push_back(pc);
                continue;
            }
            const u32string& s = pc.text;
            size_t start_offset = 0;
            bool any = false;
            for (size_t i = 0; i < s.size();) {
                const Added* best = nullptr;
                for (auto& a : added_)
                    if (a.normalized == normalized && !a.content.empty() && i + a.content.size() <= s.size() &&
                        (!best || a.content.size() > best->content.size()) &&
                        std::equal(a.content.begin(), a.content.end(), s.begin() + (long)i))
                        best = &a;
                if (!best) {
                    ++i;
                    continue;
                }
                size_t start = i, stop = i + best->content.size();
                if (best->single_word) {
                    bool ok_l = start == 0 || !is_word_char(s[start - 1]);
                    bool ok_r = stop == s.size() || !is_word_char(s[stop]);
                    if (!ok_l || !ok_r) {
                        ++i;
                        continue;
                    }
                }
                if (best->lstrip) {
                    size_t ns = start;
                    while (ns > 0 && is_white_space(s[ns - 1])) --ns;
                    start = std::max(ns, start_offset);
                }
                if (best->rstrip)
                    while (stop < s.size() && is_white_space(s[stop])) ++stop;
                if (start_offset < start)
                    out.push_back({u32string(s.begin() + (long)start_offset, s.begin() + (long)start), -1,
                                   pc.at_start && start_offset == 0});
                out.push_back({best->content, best->id, false});
                start_offset = stop;
                i = stop;
                any = true;
            }
            if (!any) {
                out.push_back(pc);
            } else if (start_offset < s.size()) {
                out.push_back({u32string(s.begin() + (long)start_offset, s.end()), -1, false});
            }
        }
        pieces.swap(out);
    }

    // ------------------------------------------------------------------ normalizers
    using Norm = std::function<void(u32string&)>;
    Norm normalizer_;

    static Norm make_normalizer(const json& j) {
        std::string t = j.at("type").get<std::string>();
        if (t == "Sequence") {
            std::vector<Norm> v;
            for (auto& n : j.at("normalizers")) v.push_back(make_normalizer(n));
            return [v](u32string& s) {
                for (auto& f : v) f(s);
            };
        }
        if (t == "NFC") return [](u32string& s) { s = nfc(s); };
        if (t == "NFD") return [](u32string& s) { s = nfd(s); };
        if (t == "NFKC") return [](u32string& s) { s = nfkc(s); };
        if (t == "NFKD") return [](u32string& s) { s = nfkd(s); };
        if (t == "Lowercase") return [](u32string& s) { s = detail::lowercase(s); };
        if (t == "StripAccents")
            return [](u32string& s) {
                u32string o;
                for (uint32_t c : s)
                    if (!legacy8_mark_nonspacing(c)) o.push_back(c);
                s.swap(o);
            };
        if (t == "Strip") {
            bool l = j.value("strip_left", true), r = j.value("strip_right", true);
            return [l, r](u32string& s) {
                size_t a = 0, b = s.size();
                if (l)
                    while (a < b && is_white_space(s[a])) ++a;
                if (r)
                    while (b > a && is_white_space(s[b - 1])) --b;
                s = u32string(s.begin() + (long)a, s.begin() + (long)b);
            };
        }
        if (t == "Prepend") {
            u32string p = decode_utf8(j.at("prepend").get<std::string>());
            return [p](u32string& s) {
                if (!s.empty()) s.insert(s.begin(), p.begin(), p.end());
            };
        }
        if (t == "Replace") {
            auto pat = std::make_shared<detail::Pattern>(j.at("pattern"));
            u32string content = decode_utf8(j.at("content").get<std::string>());
            return [pat, content](u32string& s) {
                auto m = pat->find(s);
                if (m.empty()) return;
                u32string o;
                size_t prev = 0;
                for (auto [a, b] : m) {
                    o.insert(o.end(), s.begin() + (long)prev, s.begin() + (long)a);
                    o.insert(o.end(), content.begin(), content.end());
                    prev = b;
                }
                o.insert(o.end(), s.begin() + (long)prev, s.end());
                s.swap(o);
            };
        }
        if (t == "ByteLevel") return [](u32string& s) { s = detail::bytes_to_chars(s); };
        if (t == "Precompiled") {
            if (!j.contains("precompiled_charsmap") || j["precompiled_charsmap"].is_null()) return [](u32string&) {};
            auto pc = std::make_shared<detail::Precompiled>(j["precompiled_charsmap"].get<std::string>());
            return [pc](u32string& s) { s = pc->apply(s); };
        }
        if (t == "BertNormalizer") {
            bool clean = j.value("clean_text", true), chinese = j.value("handle_chinese_chars", true);
            bool lower = j.value("lowercase", true);
            bool strip = j.contains("strip_accents") && !j["strip_accents"].is_null() ? j["strip_accents"].get<bool>() : lower;
            return [=](u32string& s) {
                if (clean) {
                    u32string o;
                    for (uint32_t c : s) {
                        if (c == 0 || c == 0xFFFD) continue;
                        if (c != '\t' && c != '\n' && c != '\r' && legacy8_other(c)) continue;
                        o.push_back(is_white_space(c) ? ' ' : c);
                    }
                    s.swap(o);
                }
                if (chinese) {
                    u32string o;
                    for (uint32_t c : s) {
                        if (detail::is_chinese_char(c)) {
                            o.push_back(' ');
                            o.push_back(c);
                            o.push_back(' ');
                        } else {
                            o.push_back(c);
                        }
                    }
                    s.swap(o);
                }
                if (strip) {
                    u32string o;
                    for (uint32_t c : nfd(s))
                        if (!legacy8_mark_nonspacing(c)) o.push_back(c);
                    s.swap(o);
                }
                if (lower) s = detail::lowercase(s);
            };
        }
        throw std::runtime_error("unsupported normalizer " + t);
    }

    // ------------------------------------------------------------------ pre-tokenizers
    struct Split {
        u32string s;
        bool at_start;
    };
    using Pre = std::function<void(std::vector<Split>&)>;
    Pre pre_;

    // apply fn to each split, producing new splits; only the first piece keeps at_start
    template <class F>
    static void each(std::vector<Split>& v, F fn) {
        std::vector<Split> out;
        for (auto& sp : v) {
            auto pieces = fn(sp);
            bool first = true;
            for (auto& p : pieces) {
                if (!p.empty()) out.push_back({std::move(p), sp.at_start && first});
                first = false;
            }
        }
        v.swap(out);
    }

    static Pre make_pre(const json& j) {
        using namespace detail;
        std::string t = j.at("type").get<std::string>();
        if (t == "Sequence") {
            std::vector<Pre> v;
            for (auto& p : j.at("pretokenizers")) v.push_back(make_pre(p));
            return [v](std::vector<Split>& s) {
                for (auto& f : v) f(s);
            };
        }
        if (t == "ByteLevel") {
            bool prefix = j.value("add_prefix_space", true), use_regex = j.value("use_regex", true);
            auto re = std::make_shared<Regex>("'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+");
            return [prefix, use_regex, re](std::vector<Split>& v) {
                each(v, [&](Split& sp) {
                    u32string s = sp.s;
                    if (prefix && (s.empty() || s[0] != ' ')) s.insert(s.begin(), ' ');
                    std::vector<u32string> parts =
                        use_regex ? split_spans(s, cover(re->find_all(s), s.size()), Behavior::Isolated) : std::vector<u32string>{s};
                    for (auto& p : parts) p = bytes_to_chars(p);
                    return parts;
                });
            };
        }
        if (t == "Split") {
            auto pat = std::make_shared<Pattern>(j.at("pattern"));
            Behavior b = parse_behavior(j.at("behavior").get<std::string>());
            bool invert = j.value("invert", false);
            return [pat, b, invert](std::vector<Split>& v) {
                each(v, [&](Split& sp) {
                    auto m = cover(pat->find(sp.s), sp.s.size());
                    if (invert)
                        for (auto& x : m) x.second = !x.second;
                    return split_spans(sp.s, m, b);
                });
            };
        }
        if (t == "WhitespaceSplit")
            return [](std::vector<Split>& v) {
                each(v, [](Split& sp) {
                    return split_spans(sp.s, cover(char_matches(sp.s, is_white_space), sp.s.size()), Behavior::Removed);
                });
            };
        if (t == "Whitespace") {
            auto re = std::make_shared<Regex>("\\w+|[^\\w\\s]+");
            return [re](std::vector<Split>& v) {
                each(v, [&](Split& sp) {
                    auto m = cover(re->find_all(sp.s), sp.s.size());
                    for (auto& x : m) x.second = !x.second;  // keep the matches
                    return split_spans(sp.s, m, Behavior::Removed);
                });
            };
        }
        if (t == "BertPreTokenizer")
            return [](std::vector<Split>& v) {
                each(v, [](Split& sp) {
                    return split_spans(sp.s, cover(char_matches(sp.s, is_white_space), sp.s.size()), Behavior::Removed);
                });
                each(v, [](Split& sp) {
                    return split_spans(sp.s, cover(char_matches(sp.s, is_bert_punc), sp.s.size()), Behavior::Isolated);
                });
            };
        if (t == "Punctuation") {
            Behavior b = parse_behavior(j.value("behavior", std::string("Isolated")));
            return [b](std::vector<Split>& v) {
                each(v, [&](Split& sp) { return split_spans(sp.s, cover(char_matches(sp.s, is_bert_punc), sp.s.size()), b); });
            };
        }
        if (t == "Digits") {
            bool individual = j.value("individual_digits", false);
            return [individual](std::vector<Split>& v) {
                each(v, [&](Split& sp) {
                    auto m = cover(char_matches(sp.s, [](uint32_t c) { return is_number(category(c)); }), sp.s.size());
                    return split_spans(sp.s, m, individual ? Behavior::Isolated : Behavior::Contiguous);
                });
            };
        }
        if (t == "CharDelimiterSplit") {
            u32string d = decode_utf8(j.at("delimiter").get<std::string>());
            return [d](std::vector<Split>& v) {
                each(v, [&](Split& sp) {
                    return split_spans(sp.s, cover(char_matches(sp.s, [&](uint32_t c) { return c == d[0]; }), sp.s.size()),
                                       Behavior::Removed);
                });
            };
        }
        if (t == "Metaspace") {
            uint32_t rep = decode_utf8(j.value("replacement", std::string("\xE2\x96\x81")))[0];
            std::string scheme = j.contains("prepend_scheme") ? j["prepend_scheme"].get<std::string>()
                                                              : (j.value("add_prefix_space", true) ? "always" : "never");
            bool split = j.value("split", true);
            return [rep, scheme, split](std::vector<Split>& v) {
                each(v, [&](Split& sp) {
                    u32string s = sp.s;
                    for (auto& c : s)
                        if (c == ' ') c = rep;
                    bool starts = !s.empty() && s[0] == rep;
                    if ((scheme == "always" && !starts) || (scheme == "first" && !starts && sp.at_start)) s.insert(s.begin(), rep);
                    if (!split) return std::vector<u32string>{s};
                    return split_spans(s, cover(char_matches(s, [&](uint32_t c) { return c == rep; }), s.size()),
                                       Behavior::MergedWithNext);
                });
            };
        }
        throw std::runtime_error("unsupported pre_tokenizer " + t);
    }

    // ------------------------------------------------------------------ encode
    void encode_into(const std::string& text, Encoding& e) const {
        std::vector<Piece> pieces{{decode_utf8(text), -1, true}};
        split_added(pieces, false);
        for (auto& p : pieces)
            if (p.id < 0 && normalizer_) normalizer_(p.text);
        split_added(pieces, true);
        for (auto& p : pieces) {
            if (p.id >= 0) {
                e.ids.push_back(p.id);
                continue;
            }
            if (p.text.empty()) continue;
            std::vector<Split> splits{{p.text, p.at_start}};
            if (pre_) pre_(splits);
            for (auto& sp : splits) model_tokenize(sp.s, e.ids);
        }
        for (int id : e.ids) e.tokens.push_back(id_to_token(id));
    }

    void post_process(const json& pp, Encoding& e) const {
        std::string t = pp.at("type").get<std::string>();
        if (t == "Sequence") {
            for (auto& p : pp.at("processors")) post_process(p, e);
            return;
        }
        if (t == "ByteLevel") return;  // offsets only
        Encoding o;
        auto special = [&](int id, const std::string& tokstr, int type_id) {
            o.ids.push_back(id);
            o.tokens.push_back(tokstr);
            o.type_ids.push_back(type_id);
            o.special_tokens_mask.push_back(1);
        };
        auto seq = [&](int type_id) {
            for (size_t i = 0; i < e.ids.size(); ++i) {
                o.ids.push_back(e.ids[i]);
                o.tokens.push_back(e.tokens[i]);
                o.type_ids.push_back(type_id);
                o.special_tokens_mask.push_back(0);
            }
        };
        if (t == "TemplateProcessing") {
            for (auto& item : pp.at("single")) {
                if (item.contains("SpecialToken")) {
                    auto& st = item["SpecialToken"];
                    auto& sp = pp.at("special_tokens").at(st.at("id").get<std::string>());
                    for (size_t k = 0; k < sp.at("ids").size(); ++k)
                        special(sp["ids"][k].get<int>(), sp["tokens"][k].get<std::string>(), st.value("type_id", 0));
                } else {
                    seq(item.at("Sequence").value("type_id", 0));
                }
            }
        } else if (t == "BertProcessing" || t == "RobertaProcessing") {
            special(pp.at("cls").at(1).get<int>(), pp["cls"][0].get<std::string>(), 0);
            seq(0);
            special(pp.at("sep").at(1).get<int>(), pp["sep"][0].get<std::string>(), 0);
        } else {
            throw std::runtime_error("unsupported post_processor " + t);
        }
        e = std::move(o);
    }

    // ------------------------------------------------------------------ decoders
    using Dec = std::function<std::vector<std::string>(const std::vector<std::string>&)>;
    Dec decoder_;

    static std::string replace_all(std::string s, const std::string& from, const std::string& to) {
        if (from.empty()) return s;
        std::string out;
        size_t pos = 0, f;
        while ((f = s.find(from, pos)) != std::string::npos) {
            out += s.substr(pos, f - pos) + to;
            pos = f + from.size();
        }
        return out + s.substr(pos);
    }

    static Dec make_decoder(const json& j) {
        std::string t = j.at("type").get<std::string>();
        if (t == "Sequence") {
            std::vector<Dec> v;
            for (auto& d : j.at("decoders")) v.push_back(make_decoder(d));
            return [v](const std::vector<std::string>& toks) {
                std::vector<std::string> r = toks;
                for (auto& f : v) r = f(r);
                return r;
            };
        }
        if (t == "ByteLevel")
            return [](const std::vector<std::string>& toks) {
                std::string bytes;
                const auto& m = detail::ByteMap::get().c2b;
                for (auto& tk : toks) {
                    u32string cs = decode_utf8(tk);
                    std::string b;
                    bool ok = true;
                    for (uint32_t c : cs) {
                        auto it = m.find(c);
                        if (it == m.end()) {
                            ok = false;
                            break;
                        }
                        b += (char)it->second;
                    }
                    bytes += ok ? b : tk;
                }
                return std::vector<std::string>{utf8_lossy(bytes)};
            };
        if (t == "WordPiece") {
            std::string prefix = j.value("prefix", std::string("##"));
            bool cleanup = j.value("cleanup", true);
            return [prefix, cleanup](const std::vector<std::string>& toks) {
                std::vector<std::string> r;
                for (size_t i = 0; i < toks.size(); ++i) {
                    std::string tk = toks[i];
                    if (i != 0) {
                        if (tk.compare(0, prefix.size(), prefix) == 0) tk = tk.substr(prefix.size());
                        else tk = " " + tk;
                    }
                    if (cleanup) {
                        tk = replace_all(tk, " .", ".");
                        tk = replace_all(tk, " ?", "?");
                        tk = replace_all(tk, " !", "!");
                        tk = replace_all(tk, " ,", ",");
                        tk = replace_all(tk, " ' ", "'");
                        tk = replace_all(tk, " n't", "n't");
                        tk = replace_all(tk, " 'm", "'m");
                        tk = replace_all(tk, " do not", " don't");
                        tk = replace_all(tk, " 's", "'s");
                        tk = replace_all(tk, " 've", "'ve");
                        tk = replace_all(tk, " 're", "'re");
                    }
                    r.push_back(tk);
                }
                return r;
            };
        }
        if (t == "Metaspace") {
            std::string rep = j.value("replacement", std::string("\xE2\x96\x81"));
            std::string scheme = j.contains("prepend_scheme") ? j["prepend_scheme"].get<std::string>()
                                                              : (j.value("add_prefix_space", true) ? "always" : "never");
            return [rep, scheme](const std::vector<std::string>& toks) {
                std::vector<std::string> r;
                for (size_t i = 0; i < toks.size(); ++i)
                    r.push_back(replace_all(toks[i], rep, i == 0 && scheme != "never" ? "" : " "));
                return r;
            };
        }
        if (t == "BPEDecoder") {
            std::string suffix = j.value("suffix", std::string("</w>"));
            return [suffix](const std::vector<std::string>& toks) {
                std::vector<std::string> r;
                for (size_t i = 0; i < toks.size(); ++i) r.push_back(replace_all(toks[i], suffix, i + 1 == toks.size() ? "" : " "));
                return r;
            };
        }
        if (t == "ByteFallback")
            return [](const std::vector<std::string>& toks) {
                std::vector<std::string> r;
                std::string bytes;
                size_t nbytes = 0;
                auto flush = [&] {
                    if (!nbytes) return;
                    u32string chk = decode_utf8(bytes);
                    if (to_utf8(chk) == bytes) r.push_back(bytes);
                    else
                        for (size_t k = 0; k < nbytes; ++k) r.push_back("\xEF\xBF\xBD");
                    bytes.clear(), nbytes = 0;
                };
                for (auto& tk : toks) {
                    if (tk.size() == 6 && tk.compare(0, 3, "<0x") == 0 && tk[5] == '>') {
                        bytes += (char)std::stoi(tk.substr(3, 2), nullptr, 16);
                        ++nbytes;
                    } else {
                        flush();
                        r.push_back(tk);
                    }
                }
                flush();
                return r;
            };
        if (t == "Fuse")
            return [](const std::vector<std::string>& toks) {
                std::string s;
                for (auto& tk : toks) s += tk;
                return std::vector<std::string>{s};
            };
        if (t == "Strip") {
            std::string content = j.value("content", std::string(" "));
            size_t start = j.value("start", (size_t)0), stop = j.value("stop", (size_t)0);
            return [content, start, stop](const std::vector<std::string>& toks) {
                std::vector<std::string> r;
                for (auto tk : toks) {
                    u32string s = decode_utf8(tk);
                    uint32_t c = decode_utf8(content)[0];
                    size_t a = 0, b = s.size();
                    for (size_t k = 0; k < start && a < b && s[a] == c; ++k) ++a;
                    for (size_t k = 0; k < stop && b > a && s[b - 1] == c; ++k) --b;
                    r.push_back(to_utf8(s.data() + a, b - a));
                }
                return r;
            };
        }
        if (t == "Replace") {
            auto pat = std::make_shared<detail::Pattern>(j.at("pattern"));
            u32string content = decode_utf8(j.at("content").get<std::string>());
            return [pat, content](const std::vector<std::string>& toks) {
                std::vector<std::string> r;
                for (auto& tk : toks) {
                    u32string s = decode_utf8(tk), o;
                    size_t prev = 0;
                    for (auto [a, b] : pat->find(s)) {
                        o.insert(o.end(), s.begin() + (long)prev, s.begin() + (long)a);
                        o.insert(o.end(), content.begin(), content.end());
                        prev = b;
                    }
                    o.insert(o.end(), s.begin() + (long)prev, s.end());
                    r.push_back(to_utf8(o));
                }
                return r;
            };
        }
        throw std::runtime_error("unsupported decoder " + t);
    }

    json post_;
};

}  // namespace hf
}  // namespace tok
