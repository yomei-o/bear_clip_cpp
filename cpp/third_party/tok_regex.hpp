// tok_regex.hpp - a small backtracking regex engine over Unicode code points, enough
// for the pre-tokenizer patterns of tiktoken and Hugging Face tokenizers:
//   \p{L} \p{Lu} \p{N} ... \P{..}  \s \S \d \D \w \W  [..] [^..]  .  (?:..) (?i:..) (..)
//   (?=..) (?!..)  * + ? {n,m}  lazy (??, *?)  possessive (?+, ++, *+)  ^ $  |
// Semantics are leftmost-first (Perl / Oniguruma / fancy-regex), matching what the
// original libraries produce.
#pragma once

#include "tok_unicode.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tok {

class Regex {
public:
    explicit Regex(const std::string& pattern) : pat_(decode_utf8(pattern)) {
        root_ = parse_alt(false);
        if (pos_ != pat_.size()) error("unexpected ')'");
        pat_.clear();
    }

    // Non-overlapping matches as [start, end) code-point index pairs (empty matches skipped).
    std::vector<std::pair<size_t, size_t>> find_all(const u32string& s) const {
        std::vector<uint8_t> cats(s.size());
        for (size_t i = 0; i < s.size(); ++i) cats[i] = (uint8_t)category(s[i]);
        Ctx c{s.data(), cats.data(), s.size()};
        std::vector<std::pair<size_t, size_t>> out;
        for (size_t p = 0; p < s.size();) {
            size_t end = 0;
            Frame fin{F_END, 0, 0, 0, 0, nullptr, &end};
            if (m(c, root_, p, &fin) && end > p) {
                out.push_back({p, end});
                p = end;
            } else {
                ++p;
            }
        }
        return out;
    }

private:
    enum ItemKind : uint8_t { I_RANGE, I_CAT, I_NCAT, I_SPACE, I_NSPACE, I_WORD, I_NWORD };
    struct Item {
        ItemKind kind;
        uint32_t a = 0, b = 0, mask = 0;
    };
    struct Set {
        std::vector<Item> items;
        bool neg = false, icase = false;
        uint64_t ascii[2] = {0, 0};
    };
    enum Kind : uint8_t { N_EMPTY, N_CHAR, N_SET, N_ANY, N_SEQ, N_ALT, N_REP, N_LOOK, N_BOL, N_EOL };
    struct Node {
        Kind k = N_EMPTY;
        uint32_t c = 0;  // N_CHAR (already folded if icase)
        bool icase = false;
        int set = -1;
        std::vector<int> kids;
        int min = 0, max = 0;   // N_REP; max < 0 = unbounded
        uint8_t mode = 0;       // 0 greedy, 1 lazy, 2 possessive
        bool neg = false;       // N_LOOK
    };
    enum FrameKind : uint8_t { F_SEQ, F_REP, F_END };
    struct Frame {
        FrameKind kind;
        int node;
        size_t idx;
        int count;
        size_t start;
        const Frame* next;
        size_t* out;
    };
    struct Ctx {
        const uint32_t* s;
        const uint8_t* cat;
        size_t n;
    };

    // ------------------------------------------------------------ parsing
    u32string pat_;
    size_t pos_ = 0;
    bool icase_ = false;
    std::vector<Node> nodes_;
    std::vector<Set> sets_;
    int root_ = -1;

    [[noreturn]] void error(const std::string& what) const {
        throw std::runtime_error("tok::Regex: " + what + " at " + std::to_string(pos_));
    }
    bool more() const { return pos_ < pat_.size(); }
    uint32_t peek() const { return pat_[pos_]; }
    bool eat(uint32_t c) {
        if (more() && peek() == c) {
            ++pos_;
            return true;
        }
        return false;
    }
    int add(Node n) {
        nodes_.push_back(std::move(n));
        return (int)nodes_.size() - 1;
    }

    int parse_alt(bool in_group) {
        std::vector<int> alts{parse_seq()};
        while (eat('|')) alts.push_back(parse_seq());
        if (in_group && !eat(')')) error("missing ')'");
        if (alts.size() == 1) return alts[0];
        Node n;
        n.k = N_ALT;
        n.kids = alts;
        return add(n);
    }

    int parse_seq() {
        Node seq;
        seq.k = N_SEQ;
        while (more() && peek() != '|' && peek() != ')') {
            int a = parse_atom();
            if (a < 0) continue;  // inline flag group
            seq.kids.push_back(parse_quant(a));
        }
        if (seq.kids.size() == 1) return seq.kids[0];
        return add(seq);
    }

    int parse_quant(int atom) {
        while (more()) {
            int mn, mx;
            uint32_t c = peek();
            if (c == '*') mn = 0, mx = -1, ++pos_;
            else if (c == '+') mn = 1, mx = -1, ++pos_;
            else if (c == '?') mn = 0, mx = 1, ++pos_;
            else if (c == '{') {
                size_t save = pos_++;
                auto num = [&](int& v) {
                    bool any = false;
                    v = 0;
                    while (more() && peek() >= '0' && peek() <= '9') v = v * 10 + (int)(pat_[pos_++] - '0'), any = true;
                    return any;
                };
                if (!num(mn)) {
                    pos_ = save;
                    return atom;  // literal '{' handled by caller? treat as no quantifier
                }
                mx = mn;
                if (eat(',')) {
                    if (!num(mx)) mx = -1;
                }
                if (!eat('}')) error("bad {n,m}");
            } else {
                break;
            }
            Node r;
            r.k = N_REP;
            r.kids = {atom};
            r.min = mn;
            r.max = mx;
            if (eat('?')) r.mode = 1;
            else if (eat('+')) r.mode = 2;
            atom = add(r);
        }
        return atom;
    }

    int parse_atom() {
        uint32_t c = pat_[pos_++];
        Node n;
        switch (c) {
            case '(': {
                bool saved = icase_;
                if (eat('?')) {
                    if (eat(':')) {
                        int r = parse_alt(true);
                        icase_ = saved;
                        return r;
                    }
                    if (eat('=') || (peek() == '!' && ++pos_)) {
                        n.k = N_LOOK;
                        n.neg = pat_[pos_ - 1] == '!';
                        n.kids = {parse_alt(true)};
                        icase_ = saved;
                        return add(n);
                    }
                    if (peek() == '<') error("lookbehind is not supported");
                    // flags: (?i) (?i:...) (?-i:...)
                    bool on = true, flag = icase_;
                    while (more() && peek() != ':' && peek() != ')') {
                        uint32_t f = pat_[pos_++];
                        if (f == '-') on = false;
                        else if (f == 'i') flag = on;
                        else if (f == 'm' || f == 's' || f == 'x' || f == 'u') {
                            if (f != 'u' && on) error("flag not supported");
                        } else error("bad group flag");
                    }
                    if (eat(')')) {  // (?i) applies to the rest of the enclosing group
                        icase_ = flag;
                        return -1;
                    }
                    if (!eat(':')) error("bad group");
                    icase_ = flag;
                    int r = parse_alt(true);
                    icase_ = saved;
                    return r;
                }
                int r = parse_alt(true);
                icase_ = saved;
                return r;
            }
            case '[': return parse_class();
            case '.': {
                Set s;
                s.neg = true;
                s.items.push_back({I_RANGE, '\n', '\n'});
                return add_set(std::move(s));
            }
            case '^': n.k = N_BOL; return add(n);
            case '$': n.k = N_EOL; return add(n);
            case '\\': return parse_escape(false, nullptr);
            default: return literal(c);
        }
    }

    int literal(uint32_t c) {
        Node n;
        n.k = N_CHAR;
        n.icase = icase_;
        n.c = icase_ ? simple_fold(c) : c;
        return add(n);
    }

    int add_set(Set s) {
        s.icase = icase_;
        for (uint32_t c = 0; c < 128; ++c)
            if (test_set_slow(s, c)) s.ascii[c >> 6] |= 1ull << (c & 63);
        sets_.push_back(std::move(s));
        Node n;
        n.k = N_SET;
        n.set = (int)sets_.size() - 1;
        return add(n);
    }

    static uint32_t cat_mask(const std::string& name) {
        static const char* names[] = {"Cn", "Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Me", "Nd", "Nl", "No", "Pc", "Pd", "Ps",
                                      "Pe", "Pi", "Pf", "Po", "Sm", "Sc", "Sk", "So", "Zs", "Zl", "Zp", "Cc", "Cf", "Cs", "Co"};
        std::string n = name;
        static const std::pair<const char*, const char*> longn[] = {
            {"Letter", "L"}, {"Mark", "M"}, {"Number", "N"}, {"Punctuation", "P"}, {"Symbol", "S"}, {"Separator", "Z"},
            {"Other", "C"}, {"Uppercase_Letter", "Lu"}, {"Lowercase_Letter", "Ll"}, {"Decimal_Number", "Nd"}};
        for (auto& [l, s] : longn)
            if (n == l) n = s;
        uint32_t m = 0;
        for (uint32_t i = 0; i < 30; ++i) {
            std::string k = names[i];
            if (k == n || (n.size() == 1 && k[0] == n[0])) m |= 1u << i;
        }
        if (n == "Any") m = 0x3FFFFFFF;
        if (!m) throw std::runtime_error("tok::Regex: unsupported property \\p{" + name + "}");
        return m;
    }

    // Parses an escape after '\'. In a class (set != nullptr) items are added to it.
    int parse_escape(bool in_class, Set* set) {
        if (!more()) error("trailing backslash");
        uint32_t c = pat_[pos_++];
        Item it{I_RANGE};
        bool is_item = true;
        switch (c) {
            case 's': it.kind = I_SPACE; break;
            case 'S': it.kind = I_NSPACE; break;
            case 'w': it.kind = I_WORD; break;
            case 'W': it.kind = I_NWORD; break;
            case 'd': it.kind = I_CAT, it.mask = 1u << ucd::Nd; break;
            case 'D': it.kind = I_NCAT, it.mask = 1u << ucd::Nd; break;
            case 'p':
            case 'P': {
                std::string name;
                if (eat('{')) {
                    while (more() && peek() != '}') name += (char)pat_[pos_++];
                    if (!eat('}')) error("bad \\p{}");
                } else {
                    name = (char)pat_[pos_++];
                }
                bool neg = c == 'P';
                if (!name.empty() && name[0] == '^') neg = !neg, name.erase(0, 1);
                it.kind = neg ? I_NCAT : I_CAT;
                it.mask = cat_mask(name);
                break;
            }
            default: is_item = false;
        }
        if (is_item) {
            if (in_class) {
                set->items.push_back(it);
                return -1;
            }
            Set s;
            s.items.push_back(it);
            return add_set(std::move(s));
        }
        uint32_t lit = escaped_char(c);
        if (in_class) return (int)lit;  // caller handles ranges
        return literal(lit);
    }

    uint32_t escaped_char(uint32_t c) {
        switch (c) {
            case 'n': return '\n';
            case 'r': return '\r';
            case 't': return '\t';
            case 'f': return '\f';
            case 'v': return '\v';
            case 'a': return 7;
            case 'e': return 27;
            case '0': return 0;
            case 'x':
            case 'u': {
                uint32_t v = 0;
                bool brace = eat('{');
                int digits = 0, maxd = brace ? 8 : (c == 'x' ? 2 : 4);
                while (more() && digits < maxd) {
                    uint32_t h = peek();
                    int d = h >= '0' && h <= '9' ? (int)(h - '0') : h >= 'a' && h <= 'f' ? (int)(h - 'a' + 10)
                            : h >= 'A' && h <= 'F' ? (int)(h - 'A' + 10) : -1;
                    if (d < 0) break;
                    v = v * 16 + (uint32_t)d;
                    ++pos_, ++digits;
                }
                if (brace && !eat('}')) error("bad \\x{}");
                return v;
            }
            default: return c;  // escaped punctuation etc.
        }
    }

    int parse_class() {
        Set s;
        if (eat('^')) s.neg = true;
        bool first = true;
        while (more() && (peek() != ']' || first)) {
            first = false;
            uint32_t lo;
            if (eat('\\')) {
                int r = parse_escape(true, &s);
                if (r < 0) continue;
                lo = (uint32_t)r;
            } else if (peek() == '[' && pos_ + 1 < pat_.size() && pat_[pos_ + 1] == ':') {
                error("POSIX classes are not supported");
            } else {
                lo = pat_[pos_++];
            }
            uint32_t hi = lo;
            if (more() && peek() == '-' && pos_ + 1 < pat_.size() && pat_[pos_ + 1] != ']') {
                ++pos_;
                if (eat('\\')) {
                    int r = parse_escape(true, &s);
                    if (r < 0) error("bad range");
                    hi = (uint32_t)r;
                } else {
                    hi = pat_[pos_++];
                }
            }
            s.items.push_back({I_RANGE, lo, hi});
        }
        if (!eat(']')) error("missing ']'");
        return add_set(std::move(s));
    }

    // ------------------------------------------------------------ matching
    static bool is_word_cat(uint8_t cat) {
        return is_letter((ucd::Cat)cat) || is_mark((ucd::Cat)cat) || cat == ucd::Nd || cat == ucd::Nl || cat == ucd::Pc;
    }
    static bool item_match(const Item& it, uint32_t cp, uint8_t cat) {
        switch (it.kind) {
            case I_RANGE: return cp >= it.a && cp <= it.b;
            case I_CAT: return (it.mask >> cat) & 1;
            case I_NCAT: return !((it.mask >> cat) & 1);
            case I_SPACE: return is_white_space(cp);
            case I_NSPACE: return !is_white_space(cp);
            case I_WORD: return is_word_cat(cat);
            case I_NWORD: return !is_word_cat(cat);
        }
        return false;
    }
    static bool raw_set(const Set& s, uint32_t cp, uint8_t cat) {
        for (auto& it : s.items)
            if (item_match(it, cp, cat)) return true;
        return false;
    }
    static bool test_set_slow(const Set& s, uint32_t cp) {
        uint8_t cat = (uint8_t)category(cp);
        bool r = raw_set(s, cp, cat);
        if (!r && s.icase) {
            uint32_t f = simple_fold(cp);
            if (f != cp) r = raw_set(s, f, (uint8_t)category(f));
            if (!r && cp >= 'a' && cp <= 'z') r = raw_set(s, cp - 32, (uint8_t)ucd::Lu);
        }
        return r != s.neg;
    }
    bool test_set(const Set& s, uint32_t cp, uint8_t cat) const {
        if (cp < 128) return (s.ascii[cp >> 6] >> (cp & 63)) & 1;
        if (!s.icase) return raw_set(s, cp, cat) != s.neg;
        return test_set_slow(s, cp);
    }
    bool single(const Ctx& c, const Node& n, size_t p) const {
        if (p >= c.n) return false;
        if (n.k == N_CHAR) return n.icase ? simple_fold(c.s[p]) == n.c : c.s[p] == n.c;
        return test_set(sets_[(size_t)n.set], c.s[p], c.cat[p]);
    }
    static bool is_single(const Node& n) { return n.k == N_CHAR || n.k == N_SET; }

    bool cont(Ctx& c, size_t p, const Frame* k) const {
        switch (k->kind) {
            case F_END: *k->out = p; return true;
            case F_SEQ: {
                const Node& n = nodes_[(size_t)k->node];
                if (k->idx >= n.kids.size()) return cont(c, p, k->next);
                Frame f{F_SEQ, k->node, k->idx + 1, 0, 0, k->next, nullptr};
                return m(c, n.kids[k->idx], p, &f);
            }
            case F_REP:
                if (p == k->start) return cont(c, p, k->next);  // empty iteration: stop looping
                return rep(c, k->node, k->count, p, k->next);
        }
        return false;
    }

    bool rep(Ctx& c, int node, int count, size_t p, const Frame* next) const {
        const Node& n = nodes_[(size_t)node];
        bool can_more = n.max < 0 || count < n.max;
        Frame f{F_REP, node, 0, count + 1, p, next, nullptr};
        if (n.mode == 1) {
            if (count >= n.min && cont(c, p, next)) return true;
            return can_more && m(c, n.kids[0], p, &f);
        }
        if (can_more && m(c, n.kids[0], p, &f)) return true;
        return count >= n.min && cont(c, p, next);
    }

    bool m(Ctx& c, int node, size_t p, const Frame* k) const {
        const Node& n = nodes_[(size_t)node];
        switch (n.k) {
            case N_EMPTY: return cont(c, p, k);
            case N_CHAR:
            case N_SET: return single(c, n, p) && cont(c, p + 1, k);
            case N_ANY: return p < c.n && cont(c, p + 1, k);
            case N_BOL: return p == 0 && cont(c, p, k);
            case N_EOL: return p == c.n && cont(c, p, k);
            case N_SEQ: {
                if (n.kids.empty()) return cont(c, p, k);
                Frame f{F_SEQ, node, 1, 0, 0, k, nullptr};
                return m(c, n.kids[0], p, &f);
            }
            case N_ALT:
                for (int kid : n.kids)
                    if (m(c, kid, p, k)) return true;
                return false;
            case N_LOOK: {
                size_t e = 0;
                Frame f{F_END, 0, 0, 0, 0, nullptr, &e};
                bool r = m(c, n.kids[0], p, &f);
                return r != n.neg && cont(c, p, k);
            }
            case N_REP: {
                const Node& kid = nodes_[(size_t)n.kids[0]];
                size_t mx = n.max < 0 ? (size_t)-1 : (size_t)n.max, mn = (size_t)n.min;
                if (is_single(kid)) {
                    size_t len = 0;
                    while (len < mx && single(c, kid, p + len)) ++len;
                    if (len < mn) return false;
                    if (n.mode == 2) return cont(c, p + len, k);
                    if (n.mode == 1) {
                        for (size_t j = mn; j <= len; ++j)
                            if (cont(c, p + j, k)) return true;
                        return false;
                    }
                    for (size_t j = len + 1; j-- > mn;)
                        if (cont(c, p + j, k)) return true;
                    return false;
                }
                if (n.mode == 2) {  // possessive: repeat greedily, never give back
                    size_t q = p, cnt = 0;
                    while (cnt < mx) {
                        size_t e = 0;
                        Frame f{F_END, 0, 0, 0, 0, nullptr, &e};
                        if (!m(c, n.kids[0], q, &f) || e == q) break;
                        q = e, ++cnt;
                    }
                    return cnt >= mn && cont(c, q, k);
                }
                return rep(c, node, 0, p, k);
            }
        }
        return false;
    }
};

}  // namespace tok
