// tok_unicode.hpp - the Unicode pieces tokenizers need: UTF-8, general categories,
// White_Space, normalization (NFC/NFD/NFKC/NFKD), lowercase, simple case folding,
// extended grapheme clusters, lossy UTF-8 decoding.
#pragma once

#include "tok_unicode_data.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tok {

using u32string = std::vector<uint32_t>;

// ---------------------------------------------------------------- UTF-8
inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += (char)cp;
    } else if (cp < 0x800) {
        out += (char)(0xC0 | (cp >> 6));
        out += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18));
        out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    }
}

inline std::string to_utf8(const uint32_t* p, size_t n) {
    std::string s;
    s.reserve(n);
    for (size_t i = 0; i < n; ++i) append_utf8(s, p[i]);
    return s;
}
inline std::string to_utf8(const u32string& v) { return to_utf8(v.data(), v.size()); }

// Length of a valid UTF-8 sequence starting at s[i] (0 if invalid). Follows the
// well-formed byte table of Unicode 3.9 (no overlongs, no surrogates, <= U+10FFFF).
inline size_t utf8_valid_len(const unsigned char* s, size_t n, size_t i, uint32_t* cp) {
    unsigned char c = s[i];
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    size_t len;
    unsigned char lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) len = 2, *cp = c & 0x1F;
    else if (c == 0xE0) len = 3, lo = 0xA0, *cp = c & 0x0F;
    else if (c >= 0xE1 && c <= 0xEC) len = 3, *cp = c & 0x0F;
    else if (c == 0xED) len = 3, hi = 0x9F, *cp = c & 0x0F;
    else if (c >= 0xEE && c <= 0xEF) len = 3, *cp = c & 0x0F;
    else if (c == 0xF0) len = 4, lo = 0x90, *cp = c & 0x07;
    else if (c >= 0xF1 && c <= 0xF3) len = 4, *cp = c & 0x07;
    else if (c == 0xF4) len = 4, hi = 0x8F, *cp = c & 0x07;
    else return 0;
    for (size_t k = 1; k < len; ++k) {
        if (i + k >= n) return 0;
        unsigned char b = s[i + k];
        if (b < (k == 1 ? lo : 0x80) || b > (k == 1 ? hi : 0xBF)) return 0;
        *cp = (*cp << 6) | (b & 0x3F);
    }
    return len;
}

// Number of bytes making up a "maximal subpart" of an ill-formed sequence at s[i] (>= 1).
inline size_t utf8_bad_len(const unsigned char* s, size_t n, size_t i) {
    unsigned char c = s[i];
    size_t len;
    unsigned char lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c == 0xE0) len = 3, lo = 0xA0;
    else if (c >= 0xE1 && c <= 0xEC) len = 3;
    else if (c == 0xED) len = 3, hi = 0x9F;
    else if (c >= 0xEE && c <= 0xEF) len = 3;
    else if (c == 0xF0) len = 4, lo = 0x90;
    else if (c >= 0xF1 && c <= 0xF3) len = 4;
    else if (c == 0xF4) len = 4, hi = 0x8F;
    else return 1;
    size_t k = 1;
    for (; k < len && i + k < n; ++k) {
        unsigned char b = s[i + k];
        if (b < (k == 1 ? lo : 0x80) || b > (k == 1 ? hi : 0xBF)) break;
    }
    return k;
}

// Decode UTF-8; ill-formed bytes become U+FFFD (one per maximal subpart, like Python's
// errors="replace" and Rust's from_utf8_lossy). offsets (optional) gets each char's byte start.
inline u32string decode_utf8(const std::string& str, std::vector<size_t>* offsets = nullptr) {
    const unsigned char* s = (const unsigned char*)str.data();
    size_t n = str.size();
    u32string out;
    out.reserve(n);
    for (size_t i = 0; i < n;) {
        uint32_t cp;
        size_t l = utf8_valid_len(s, n, i, &cp);
        if (offsets) offsets->push_back(i);
        if (l) {
            out.push_back(cp);
            i += l;
        } else {
            out.push_back(0xFFFD);
            i += utf8_bad_len(s, n, i);
        }
    }
    return out;
}

// Bytes -> valid UTF-8 string, replacing ill-formed parts with U+FFFD.
inline std::string utf8_lossy(const std::string& bytes) { return to_utf8(decode_utf8(bytes)); }

// ---------------------------------------------------------------- properties
namespace detail {
inline uint32_t range_lookup(const uint32_t* rows, size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < rows[mid * 3]) hi = mid;
        else if (cp > rows[mid * 3 + 1]) lo = mid + 1;
        else return rows[mid * 3 + 2];
    }
    return 0;
}
}  // namespace detail

inline ucd::Cat category(uint32_t cp) {
    if (cp < 0x80) {  // fast path
        static const struct T {
            uint8_t c[128];
            T() {
                for (uint32_t i = 0; i < 128; ++i) c[i] = (uint8_t)detail::range_lookup(ucd::cat_ranges, ucd::cat_ranges_n, i);
            }
        } t;
        return (ucd::Cat)t.c[cp];
    }
    return (ucd::Cat)detail::range_lookup(ucd::cat_ranges, ucd::cat_ranges_n, cp);
}
inline bool is_letter(ucd::Cat c) { return c >= ucd::Lu && c <= ucd::Lo; }
inline bool is_mark(ucd::Cat c) { return c >= ucd::Mn && c <= ucd::Me; }
inline bool is_number(ucd::Cat c) { return c >= ucd::Nd && c <= ucd::No; }
inline bool is_punct(ucd::Cat c) { return c >= ucd::Pc && c <= ucd::Po; }
inline bool is_symbol(ucd::Cat c) { return c >= ucd::Sm && c <= ucd::So; }
inline bool is_separator(ucd::Cat c) { return c >= ucd::Zs && c <= ucd::Zp; }
inline bool is_other(ucd::Cat c) { return c == ucd::Cn || (c >= ucd::Cc && c <= ucd::Co); }

// The White_Space property (Rust char::is_whitespace, regex \s).
inline bool is_white_space(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// Unicode 8.0 general-category tests, as used by the Rust `unicode_categories` crate
// inside Hugging Face's BertNormalizer / BertPreTokenizer / StripAccents / Punctuation.
inline uint32_t legacy8(uint32_t cp) { return detail::range_lookup(ucd::legacy8_ranges, ucd::legacy8_ranges_n, cp); }
inline bool legacy8_mark_nonspacing(uint32_t cp) { return cp >= 0x300 && (legacy8(cp) & 1); }
inline bool legacy8_punctuation(uint32_t cp) { return legacy8(cp) & 2; }
inline bool legacy8_other(uint32_t cp) { return legacy8(cp) & 4; }

inline uint8_t combining_class(uint32_t cp) {
    if (cp < 0x300) return 0;
    return (uint8_t)detail::range_lookup(ucd::ccc_ranges, ucd::ccc_ranges_n, cp);
}

inline uint8_t grapheme_break(uint32_t cp, bool* ext_pict = nullptr) {
    uint32_t v = detail::range_lookup(ucd::gcb_ranges, ucd::gcb_ranges_n, cp);
    if (ext_pict) *ext_pict = (v & 16) != 0;
    return (uint8_t)(v & 15);
}

// Full lowercase mapping of one char (Rust char::to_lowercase).
inline void append_lower(u32string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(cp >= 'A' && cp <= 'Z' ? cp + 32 : cp);
        return;
    }
    size_t lo = 0, hi = ucd::lower_n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        uint32_t k = ucd::lower_rows[mid * 3];
        if (cp < k) hi = mid;
        else if (cp > k) lo = mid + 1;
        else {
            for (uint32_t j = 0; j < ucd::lower_rows[mid * 3 + 2]; ++j) out.push_back(ucd::lower_pool[ucd::lower_rows[mid * 3 + 1] + j]);
            return;
        }
    }
    out.push_back(cp);
}

// Simple case folding (for case-insensitive regex literals).
inline uint32_t simple_fold(uint32_t cp) {
    if (cp < 0x80) return cp >= 'A' && cp <= 'Z' ? cp + 32 : cp;
    size_t lo = 0, hi = ucd::fold_n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        uint32_t k = ucd::fold_rows[mid * 2];
        if (cp < k) hi = mid;
        else if (cp > k) lo = mid + 1;
        else return ucd::fold_rows[mid * 2 + 1];
    }
    return cp;
}

// ---------------------------------------------------------------- normalization
namespace detail {
constexpr uint32_t SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7;
constexpr uint32_t LCount = 19, VCount = 21, TCount = 28, NCount = VCount * TCount, SCount = LCount * NCount;

inline void decompose_char(u32string& out, uint32_t cp, bool compat) {
    if (cp < 0xC0) {
        if (!compat || cp < 0xA0) {
            out.push_back(cp);
            return;
        }
    }
    if (cp >= SBase && cp < SBase + SCount) {
        uint32_t s = cp - SBase;
        out.push_back(LBase + s / NCount);
        out.push_back(VBase + (s % NCount) / TCount);
        if (s % TCount) out.push_back(TBase + s % TCount);
        return;
    }
    size_t lo = 0, hi = ucd::decomp_n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        uint32_t k = ucd::decomp_rows[mid * 5];
        if (cp < k) hi = mid;
        else if (cp > k) lo = mid + 1;
        else {
            uint32_t off = ucd::decomp_rows[mid * 5 + (compat ? 3 : 1)], len = ucd::decomp_rows[mid * 5 + (compat ? 4 : 2)];
            for (uint32_t j = 0; j < len; ++j) out.push_back(ucd::decomp_pool[off + j]);
            return;
        }
    }
    out.push_back(cp);
}

inline bool compose_pair(uint32_t a, uint32_t b, uint32_t* c) {
    if (a >= LBase && a < LBase + LCount && b >= VBase && b < VBase + VCount) {
        *c = SBase + ((a - LBase) * VCount + (b - VBase)) * TCount;
        return true;
    }
    if (a >= SBase && a < SBase + SCount && (a - SBase) % TCount == 0 && b > TBase && b < TBase + TCount) {
        *c = a + (b - TBase);
        return true;
    }
    size_t lo = 0, hi = ucd::comp_n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        uint32_t ka = ucd::comp_rows[mid * 3], kb = ucd::comp_rows[mid * 3 + 1];
        if (a < ka || (a == ka && b < kb)) hi = mid;
        else if (a > ka || (a == ka && b > kb)) lo = mid + 1;
        else {
            *c = ucd::comp_rows[mid * 3 + 2];
            return true;
        }
    }
    return false;
}

inline void canonical_order(u32string& s) {
    // stable sort of each run of non-starters by combining class
    for (size_t i = 0; i < s.size();) {
        if (combining_class(s[i]) == 0) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < s.size() && combining_class(s[j]) != 0) ++j;
        if (j - i > 1)
            std::stable_sort(s.begin() + i, s.begin() + j,
                             [](uint32_t a, uint32_t b) { return combining_class(a) < combining_class(b); });
        i = j;
    }
}

inline u32string compose(const u32string& s) {
    u32string out;
    out.reserve(s.size());
    long starter = -1;
    int last_cc = -1;  // ccc of the last char kept after the starter (-1: none)
    for (uint32_t ch : s) {
        int cc = combining_class(ch);
        if (starter >= 0) {
            bool blocked = last_cc != -1 && (last_cc == 0 || last_cc >= cc);
            uint32_t comp;
            if (!blocked && compose_pair(out[(size_t)starter], ch, &comp)) {
                out[(size_t)starter] = comp;
                continue;
            }
        }
        if (cc == 0) {
            starter = (long)out.size();
            last_cc = -1;
        } else {
            last_cc = cc;
        }
        out.push_back(ch);
    }
    return out;
}
}  // namespace detail

inline u32string nfd(const u32string& s, bool compat = false) {
    u32string out;
    out.reserve(s.size());
    for (uint32_t c : s) detail::decompose_char(out, c, compat);
    detail::canonical_order(out);
    return out;
}
inline u32string nfkd(const u32string& s) { return nfd(s, true); }
inline u32string nfc(const u32string& s) {
    bool ascii = true;
    for (uint32_t c : s)
        if (c >= 0x300) {
            ascii = false;
            break;
        }
    if (ascii) return s;
    return detail::compose(nfd(s));
}
inline u32string nfkc(const u32string& s) { return detail::compose(nfd(s, true)); }

// ---------------------------------------------------------------- graphemes
// Extended grapheme cluster boundaries (UAX #29 GB3-GB13; GB9c not implemented).
// Returns the start index of each cluster plus s.size() at the end.
inline std::vector<size_t> grapheme_bounds(const u32string& s) {
    using namespace ucd;
    std::vector<size_t> b;
    if (s.empty()) {
        b.push_back(0);
        return b;
    }
    b.push_back(0);
    bool prev_ep;
    uint8_t prev = grapheme_break(s[0], &prev_ep);
    bool ep_zwj_seq = prev_ep;  // inside ExtPict Extend* (ZWJ)?
    int ri_run = prev == G_Regional_Indicator ? 1 : 0;
    for (size_t i = 1; i < s.size(); ++i) {
        bool ep;
        uint8_t cur = grapheme_break(s[i], &ep);
        bool brk;
        if (prev == G_CR && cur == G_LF) brk = false;
        else if (prev == G_Control || prev == G_CR || prev == G_LF) brk = true;
        else if (cur == G_Control || cur == G_CR || cur == G_LF) brk = true;
        else if (prev == G_L && (cur == G_L || cur == G_V || cur == G_LV || cur == G_LVT)) brk = false;
        else if ((prev == G_LV || prev == G_V) && (cur == G_V || cur == G_T)) brk = false;
        else if ((prev == G_LVT || prev == G_T) && cur == G_T) brk = false;
        else if (cur == G_Extend || cur == G_ZWJ || cur == G_SpacingMark) brk = false;
        else if (prev == G_Prepend) brk = false;
        else if (prev == G_ZWJ && ep && ep_zwj_seq) brk = false;
        else if (prev == G_Regional_Indicator && cur == G_Regional_Indicator && ri_run % 2 == 1) brk = false;
        else brk = true;
        if (brk) b.push_back(i);
        // state for GB11 / GB12-13
        if (ep) ep_zwj_seq = true;
        else if (!(cur == G_Extend || cur == G_ZWJ)) ep_zwj_seq = false;
        if (cur == G_Regional_Indicator) ri_run = (prev == G_Regional_Indicator && !brk) || prev == G_Regional_Indicator ? ri_run + 1 : 1;
        else ri_run = 0;
        prev = cur;
    }
    b.push_back(s.size());
    return b;
}

}  // namespace tok
