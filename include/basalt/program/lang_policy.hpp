// include/basalt/program/lang_policy.hpp - UTF-8 byte-level DFA language output policy + CH_TOOL + MTHR guard.
//
// Core ByteDfa / CompiledPolicy (.q4lp v4 format) adapted from Burntgogi/qwen4-35B-lang-output (Apache-2.0).
// Integrated into Basalt's decode_loop / batch_round / resample_row_mthr path for zero-overhead unhit decode.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "basalt/kernels/lang_mask.hpp"

namespace basalt::program {

namespace q4lp {

constexpr uint16_t INVALID_STATE = 0xFFFFu;
constexpr uint16_t DIST_INF = 0xFFFFu;
constexpr size_t MAX_Q4LP_BLOB_BYTES = 256u * 1024u * 1024u;
constexpr uint32_t MAX_Q4LP_VOCAB = 2000000u;
constexpr uint32_t MAX_Q4LP_EDGES = 16000000u;
constexpr uint32_t MAX_Q4LP_TOK_BYTES = 128u * 1024u * 1024u;
constexpr uint8_t CP_FORBIDDEN = 0, CP_NEUTRAL = 1, CP_BASE_GENERAL = 2, CP_BASE_KANA = 3,
                  CP_BASE_CYRL = 4, CP_COMB_GENERAL = 5, CP_COMB_KANA = 6, CP_COMB_CYRL = 7;

struct Edge {
    uint32_t token;
    uint16_t next;
    uint16_t dist;
};

struct ByteDfa {
    uint16_t num_roots = 2;
    uint16_t num_states = 2;
    std::vector<std::array<uint16_t, 256>> root_trans;
    std::vector<std::array<uint16_t, 64>> mid_trans;

    static inline uint16_t target_root(uint16_t r, uint8_t cls, uint16_t nr) noexcept {
        switch (cls) {
            case CP_NEUTRAL: return 0;
            case CP_BASE_GENERAL: return 1;
            case CP_BASE_KANA: return nr >= 3 ? 2 : INVALID_STATE;
            case CP_BASE_CYRL: return nr >= 4 ? 3 : (nr == 3 ? 2 : INVALID_STATE);
            case CP_COMB_GENERAL: return r == 0 ? INVALID_STATE : r;
            case CP_COMB_KANA: return (nr >= 3 && r == 2) ? 2 : INVALID_STATE;
            case CP_COMB_CYRL: {
                const uint16_t cyrl_r = nr >= 4 ? 3 : (nr == 3 ? 2 : INVALID_STATE);
                return (cyrl_r != INVALID_STATE && r == cyrl_r) ? cyrl_r : INVALID_STATE;
            }
            default: return INVALID_STATE;
        }
    }

    static ByteDfa build(const uint8_t* cp_class, uint16_t nr);

    inline uint16_t step_byte(uint16_t st, uint8_t b) const noexcept {
        if (st < num_roots) return root_trans[st][b];
        if (st >= num_states || b < 0x80u || b >= 0xC0u) return INVALID_STATE;
        return mid_trans[st - num_roots][b - 0x80u];
    }

    inline uint16_t step_bytes(uint16_t st, const uint8_t* p, size_t n) const noexcept {
        for (size_t i = 0; i < n && st != INVALID_STATE; ++i) st = step_byte(st, p[i]);
        return st;
    }
};

struct CompiledPolicy {
    ByteDfa dfa;
    uint32_t vocab_size = 0;
    uint32_t bit_words = 0;
    uint32_t cont_token_count = 0;
    uint16_t max_closing_dist = 0;
    std::vector<uint32_t> eos_ids, tok_offsets, root_partial_offs, mid_offs;
    std::vector<uint8_t> is_eos_flag, tok_bytes, tok_types;
    std::vector<uint16_t> closing_distance;
    std::vector<uint64_t> root_complete_bits;
    std::vector<uint64_t> target_script_bits;
    std::vector<Edge> root_partial_edges, mid_edges;

    // Precomputed 32-bit view of target_script_bits for CUDA MTHR kernel uploads.
    std::vector<uint32_t> target_script_u32;
    uint64_t cache_key = 0;

    static inline bool is_hangul_or_non_ascii_target(const uint8_t* p, size_t n) noexcept {
        const size_t i = (n > 1 && p[0] == ' ') ? 1 : 0;
        if (i >= n) return false;
        return p[i] >= 0xC2u;
    }

    static CompiledPolicy compile(const ByteDfa& dfa_in, uint32_t V, const uint32_t* offs,
                                  const uint8_t* bytes, const uint8_t* types,
                                  const uint32_t* eos, uint32_t eos_n);
    std::vector<uint8_t> serialize() const;
    static CompiledPolicy deserialize(const uint8_t* data, size_t len);

    inline uint16_t advance_token(uint16_t st, uint32_t t) const noexcept {
        if (st >= dfa.num_states || t >= vocab_size) return INVALID_STATE;
        if (is_eos_flag[t]) return st < dfa.num_roots ? st : INVALID_STATE;
        if ((tok_types[t] != 1 && tok_types[t] != 6) || tok_offsets[t + 1] <= tok_offsets[t]) return INVALID_STATE;
        const uint16_t nxt = dfa.step_bytes(st, tok_bytes.data() + tok_offsets[t], tok_offsets[t + 1] - tok_offsets[t]);
        return (nxt != INVALID_STATE && closing_distance[nxt] != DIST_INF) ? nxt : INVALID_STATE;
    }

    inline bool is_allowed(uint16_t st, uint32_t t, uint32_t rem) const noexcept {
        if (st >= dfa.num_states || t >= vocab_size) return false;
        if (st < dfa.num_roots) {
            if ((root_complete_bits[size_t(st) * bit_words + (t >> 6)] >> (t & 63u)) & 1ULL) return true;
            auto b = root_partial_edges.begin() + root_partial_offs[st];
            auto e = root_partial_edges.begin() + root_partial_offs[st + 1];
            auto it = std::lower_bound(b, e, t, [](const Edge& x, uint32_t k) { return x.token < k; });
            return it != e && it->token == t && it->dist <= rem;
        }
        const uint32_t m = st - dfa.num_roots;
        auto b = mid_edges.begin() + mid_offs[m];
        auto e = mid_edges.begin() + mid_offs[m + 1];
        auto it = std::lower_bound(b, e, t, [](const Edge& x, uint32_t k) { return x.token < k; });
        return it != e && it->token == t && it->dist <= rem;
    }

    inline void fill_valid_bitset(uint16_t st, uint32_t rem, uint64_t* out) const noexcept {
        if (st >= dfa.num_states) {
            std::memset(out, 0, size_t(bit_words) * 8);
            return;
        }
        if (st < dfa.num_roots) {
            std::memcpy(out, root_complete_bits.data() + size_t(st) * bit_words, size_t(bit_words) * 8);
            for (uint32_t i = root_partial_offs[st]; i < root_partial_offs[st + 1]; ++i) {
                if (root_partial_edges[i].dist <= rem)
                    out[root_partial_edges[i].token >> 6] |= 1ULL << (root_partial_edges[i].token & 63u);
            }
        } else {
            std::memset(out, 0, size_t(bit_words) * 8);
            const uint32_t m = st - dfa.num_roots;
            for (uint32_t i = mid_offs[m]; i < mid_offs[m + 1]; ++i) {
                if (mid_edges[i].dist <= rem)
                    out[mid_edges[i].token >> 6] |= 1ULL << (mid_edges[i].token & 63u);
            }
        }
    }
};

}  // namespace q4lp

/// Loaded bank of `.q4lp` language policies from `--lang-policy-dir`, shared read-only across slots.
class LangPolicyBank {
public:
    /// Loads all `*.q4lp` files in `dir` matching `expected_vocab`. Returns number loaded (0 on empty/error).
    size_t load_dir(const std::string& dir, uint32_t expected_vocab, std::string& err);

    /// Looks up a loaded profile by name (e.g. "ko", "ko-cjk", "en"). Returns nullptr if not found.
    std::shared_ptr<const q4lp::CompiledPolicy> get(const std::string& profile) const;

    bool empty() const { return policies_.empty(); }
    size_t size() const { return policies_.size(); }
    std::vector<std::string> profile_names() const;

private:
    std::unordered_map<std::string, std::shared_ptr<const q4lp::CompiledPolicy>> policies_;
};

/// Output channels (qwen4-35B-lang-output v0.4): CHAN_VIS runs the profile DFA, CHAN_TOOL passes `<tool_call>` bodies
/// through (or, protected, runs the DFA inside them), CHAN_THINK lets reasoning use any script under strict UTF-8.
enum class LangChannel : uint8_t {
    vis = 0,
    tool = 1,
    think = 2,
};

/// `<tool_call>` / `</tool_call>` ids. protect_body (lang_tool's third field `1`, tool_policy=ascii_plus_target)
/// applies the profile DFA inside the body; otherwise any visible text passes.
struct LangToolTokens {
    uint32_t open_id = UINT32_MAX;
    uint32_t close_id = UINT32_MAX;
    bool protect_body = false;

    inline bool enabled() const noexcept {
        return open_id != UINT32_MAX && close_id != UINT32_MAX && open_id != close_id;
    }
};

/// `<think>` / `</think>` ids for CHAN_THINK.
struct LangThinkTokens {
    uint32_t open_id = UINT32_MAX;
    uint32_t close_id = UINT32_MAX;

    inline bool enabled() const noexcept {
        return open_id != UINT32_MAX && close_id != UINT32_MAX && open_id != close_id;
    }
};

// RFC 3629 strict UTF-8 byte-completion DFA (states 0..7; 0 = scalar boundary, 0xFF = invalid).
constexpr uint8_t UTF8_ST_ROOT = 0;
constexpr uint8_t UTF8_ST_INVALID = 0xFFu;

inline uint8_t utf8_step_byte(uint8_t st, uint8_t b) noexcept {
    switch (st) {
        case 0:
            if (b < 0x80u) return 0;
            if (b >= 0xC2u && b <= 0xDFu) return 1;
            if (b == 0xE0u) return 4;
            if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) return 2;
            if (b == 0xEDu) return 5;
            if (b == 0xF0u) return 6;
            if (b >= 0xF1u && b <= 0xF3u) return 3;
            if (b == 0xF4u) return 7;
            return UTF8_ST_INVALID;
        case 1: return (b >= 0x80u && b <= 0xBFu) ? 0 : UTF8_ST_INVALID;
        case 2: return (b >= 0x80u && b <= 0xBFu) ? 1 : UTF8_ST_INVALID;
        case 3: return (b >= 0x80u && b <= 0xBFu) ? 2 : UTF8_ST_INVALID;
        case 4: return (b >= 0xA0u && b <= 0xBFu) ? 1 : UTF8_ST_INVALID;
        case 5: return (b >= 0x80u && b <= 0x9Fu) ? 1 : UTF8_ST_INVALID;
        case 6: return (b >= 0x90u && b <= 0xBFu) ? 2 : UTF8_ST_INVALID;
        case 7: return (b >= 0x80u && b <= 0x8Fu) ? 2 : UTF8_ST_INVALID;
        default: return UTF8_ST_INVALID;
    }
}

inline uint8_t utf8_step_bytes(uint8_t st, const uint8_t* data, size_t len) noexcept {
    for (size_t i = 0; i < len && st != UTF8_ST_INVALID; ++i) st = utf8_step_byte(st, data[i]);
    return st;
}

/// Non-empty NORMAL/BYTE token: the only tokens that carry visible text.
inline bool is_visible_text_token(const q4lp::CompiledPolicy& pol, uint32_t tok) noexcept {
    if (tok >= pol.vocab_size) return false;
    const uint8_t tt = pol.tok_types[tok];
    return (tt == 1 || tt == 6) && (pol.tok_offsets[tok + 1] > pol.tok_offsets[tok]);
}

/// Strict ROOT->ROOT check for lang_allow tokens: visible, non-EOS, not a channel control, a complete UTF-8 sequence.
inline bool is_valid_extra_allow_token(const q4lp::CompiledPolicy& pol, uint32_t tok, const LangToolTokens& tool,
                                       const LangThinkTokens& think) noexcept {
    if (tok >= pol.vocab_size || pol.is_eos_flag[tok]) return false;
    if (tool.enabled() && (tok == tool.open_id || tok == tool.close_id)) return false;
    if (think.enabled() && (tok == think.open_id || tok == think.close_id)) return false;
    if (!is_visible_text_token(pol, tok)) return false;
    const uint32_t b0 = pol.tok_offsets[tok];
    const uint32_t b1 = pol.tok_offsets[tok + 1];
    return utf8_step_bytes(UTF8_ST_ROOT, pol.tok_bytes.data() + b0, size_t(b1 - b0)) == UTF8_ST_ROOT;
}

/// Parses comma-separated token IDs (up to 64 unique IDs < vocab_size).
void parse_lang_allow_csv(const std::string& csv, uint32_t vocab_size, std::vector<uint32_t>& out);

/// Parses `open,close` or `open,close,0|1` (third field: protect_body) for CH_TOOL.
bool parse_lang_tool_csv(const std::string& csv, uint32_t vocab_size, LangToolTokens& out) noexcept;

/// Parses `open,close` or `open,close,start` for CHAN_THINK; further (retired) fields must be 0.
bool parse_lang_think_csv(const std::string& csv, uint32_t vocab_size, LangThinkTokens& out,
                          bool& start_in_think) noexcept;

/// Drops a tool or think config whose ids are out of range, EOS, or collide with the other channel's.
void sanitize_lang_channels(const q4lp::CompiledPolicy& pol, LangToolTokens& tool, LangThinkTokens& think) noexcept;

/// Passthrough CH_TOOL admissibility: never EOS, a nested opener or a think control; `</tool_call>` always; on the
/// last budget token (rem_after == 0) nothing else; otherwise any visible text.
inline bool is_lang_tool_token_allowed(const q4lp::CompiledPolicy& pol, const LangToolTokens& tool,
                                       const LangThinkTokens& think, uint32_t tok, uint32_t rem_after) noexcept {
    if (!tool.enabled() || tok >= pol.vocab_size || pol.is_eos_flag[tok]) return false;
    if (tok == tool.open_id) return false;
    if (think.enabled() && (tok == think.open_id || tok == think.close_id)) return false;
    if (tok == tool.close_id) return true;
    if (rem_after < 1u) return false;
    return is_visible_text_token(pol, tok);
}

/// UTF-8 completion tables for CHAN_THINK: the fewest tokens that return each UTF-8 state to a scalar boundary.
struct ThinkUtf8Edge {
    uint32_t tok;
    uint8_t next_st;
    uint16_t close_cost;
};

struct ThinkUtf8Tables {
    std::array<uint16_t, 8> min_close_tokens{};
    std::vector<uint64_t> root_complete_bits;
    std::vector<ThinkUtf8Edge> root_partial_edges;
    std::array<std::vector<ThinkUtf8Edge>, 8> mid_edges;
};

/// Shared, cached per (policy, tool, think).
std::shared_ptr<const ThinkUtf8Tables> think_utf8_tables(const q4lp::CompiledPolicy& pol, const LangToolTokens& tool,
                                                         const LangThinkTokens& think);

/// Shared, cached per policy: the visible-text token bitset in the CUDA layout ((vocab + 31) / 32 words), the domain of
/// MTHR's max_forbid so special/control tokens never trigger a boost.
std::shared_ptr<const std::vector<uint32_t>> visible_text_bits_u32(const q4lp::CompiledPolicy& pol);

/// The channel the reply starts in: a forward scan of the current assistant turn (after the last `turn_start_tok`,
/// when >= 0) of the prompt, so a prompt that opens `<think>` (or a forced `<tool_call>`) starts in that channel.
LangChannel detect_turn_initial_channel(const int64_t* ids, size_t n, const LangToolTokens& tool,
                                        const LangThinkTokens& think, int64_t turn_start_tok) noexcept;

/// Per-request UTF-8 byte DFA + CH_TOOL + CHAN_THINK + MTHR guard.
/// Zero GPU/PCIe overhead on unhit tokens; triggers 1-bit allow_mask + MTHR resample_row_mthr only on hits.
struct LangPolicyGuard {
    bool on = false;
    std::shared_ptr<const q4lp::CompiledPolicy> policy;
    uint16_t state = 0;
    LangChannel chan = LangChannel::vis;
    uint8_t think_utf8 = UTF8_ST_ROOT;
    LangToolTokens tool{};
    LangThinkTokens think{};
    std::shared_ptr<const ThinkUtf8Tables> think_tables;
    std::shared_ptr<const std::vector<uint32_t>> visible_bits;
    std::vector<uint32_t> extra_allow;  // sorted unique validated ROOT->ROOT token IDs
    float mthr_delta = 2.0f;
    float mthr_margin = 0.5f;

    // Telemetry counters for this request.
    uint64_t rows_checked = 0;
    uint64_t fast_unhit_rows = 0;
    uint64_t masked_hits = 0;
    uint64_t tool_rows = 0;
    uint64_t think_rows = 0;

    void reset() {
        on = false;
        policy.reset();
        state = 0;
        chan = LangChannel::vis;
        think_utf8 = UTF8_ST_ROOT;
        tool = {};
        think = {};
        think_tables.reset();
        visible_bits.reset();
        extra_allow.clear();
        mthr_delta = 2.0f;
        mthr_margin = 0.5f;
        rows_checked = fast_unhit_rows = masked_hits = tool_rows = think_rows = 0;
    }

    /// `start` is the channel the reply begins in (detect_turn_initial_channel); a disabled channel falls back to vis.
    void begin(std::shared_ptr<const q4lp::CompiledPolicy> pol, float delta, float margin,
               const std::vector<uint32_t>& allow_ids, LangToolTokens tool_toks, LangThinkTokens think_toks,
               LangChannel start) {
        reset();
        if (!pol) return;
        policy = std::move(pol);
        mthr_delta = (std::isfinite(delta) && delta >= 0.0f) ? delta : 0.0f;
        mthr_margin = std::isfinite(margin) ? margin : 0.5f;
        tool = tool_toks;
        think = think_toks;
        sanitize_lang_channels(*policy, tool, think);
        for (uint32_t t : allow_ids)
            if (is_valid_extra_allow_token(*policy, t, tool, think)) extra_allow.push_back(t);
        if (think.enabled()) think_tables = think_utf8_tables(*policy, tool, think);
        visible_bits = visible_text_bits_u32(*policy);
        chan = start;
        if (chan == LangChannel::tool && !tool.enabled()) chan = LangChannel::vis;
        if (chan == LangChannel::think && !think.enabled()) chan = LangChannel::vis;
        on = true;
    }

    inline bool is_extra_allowed(uint32_t tok) const noexcept {
        return !extra_allow.empty() && std::binary_search(extra_allow.begin(), extra_allow.end(), tok);
    }

    /// One step of (state, chan, think_utf8) on `tok` with `rem_after` tokens of budget left after it.
    inline bool token_allowed(uint32_t tok, uint32_t rem_after, uint16_t& next_st, LangChannel& next_ch,
                              uint8_t& next_u8) const noexcept {
        const auto& pol = *policy;
        if (tok >= pol.vocab_size) return false;
        next_st = state;
        next_ch = chan;
        next_u8 = think_utf8;

        if (chan == LangChannel::tool) {
            if (!tool.enabled()) return false;
            if (pol.is_eos_flag[tok] || tok == tool.open_id) return false;
            if (think.enabled() && (tok == think.open_id || tok == think.close_id)) return false;
            if (!tool.protect_body) {
                if (!is_lang_tool_token_allowed(pol, tool, think, tok, rem_after)) return false;
                if (tok == tool.close_id) {
                    next_st = 0;
                    next_ch = LangChannel::vis;
                    next_u8 = UTF8_ST_ROOT;
                }
                return true;
            }
            // Protected body: the profile DFA; `</tool_call>` only at a root; no EOS, nested controls, lang_allow or MTHR.
            if (tok == tool.close_id) {
                if (state >= pol.dfa.num_roots) return false;
                next_st = 0;
                next_ch = LangChannel::vis;
                next_u8 = UTF8_ST_ROOT;
                return true;
            }
            if (rem_after < 1u) return false;
            if (!pol.is_allowed(state, tok, rem_after - 1u)) return false;
            const uint16_t nxt = pol.advance_token(state, tok);
            if (nxt == q4lp::INVALID_STATE || pol.closing_distance[nxt] > rem_after - 1u) return false;
            next_st = nxt;
            return true;
        }

        if (chan == LangChannel::think) {
            if (!think.enabled()) return false;
            if (pol.is_eos_flag[tok] || tok == think.open_id) return false;
            if (tool.enabled() && (tok == tool.open_id || tok == tool.close_id)) return false;
            if (tok == think.close_id) {
                if (think_utf8 != UTF8_ST_ROOT) return false;
                next_st = 0;
                next_ch = LangChannel::vis;
                next_u8 = UTF8_ST_ROOT;
                return true;
            }
            if (!is_visible_text_token(pol, tok)) return false;
            const uint32_t b0 = pol.tok_offsets[tok];
            const uint32_t b1 = pol.tok_offsets[tok + 1];
            const uint8_t ns = utf8_step_bytes(think_utf8, pol.tok_bytes.data() + b0, size_t(b1 - b0));
            if (ns >= 8u) return false;
            const uint16_t ucost = think_tables ? think_tables->min_close_tokens[ns] : (ns == 0u ? 0u : 1u);
            if (ucost == q4lp::DIST_INF || rem_after < uint32_t(ucost)) return false;
            next_u8 = ns;
            return true;
        }

        // CHAN_VIS
        if (pol.is_eos_flag[tok]) return state < pol.dfa.num_roots;
        if (tool.enabled()) {
            if (tok == tool.open_id) {
                if (state >= pol.dfa.num_roots || rem_after < 1u) return false;
                next_st = 0;
                next_ch = LangChannel::tool;
                return true;
            }
            if (tok == tool.close_id) return false;
        }
        if (think.enabled()) {
            if (tok == think.open_id) {
                if (state >= pol.dfa.num_roots || rem_after < 1u) return false;
                next_st = 0;
                next_ch = LangChannel::think;
                next_u8 = UTF8_ST_ROOT;
                return true;
            }
            if (tok == think.close_id) return false;
        }
        // The DFA first, so a token both DFA-valid and in lang_allow keeps its root.
        if (pol.is_allowed(state, tok, rem_after)) {
            const uint16_t nxt = pol.advance_token(state, tok);
            if (nxt != q4lp::INVALID_STATE && pol.closing_distance[nxt] <= rem_after) {
                next_st = nxt;
                return true;
            }
        }
        if (state < pol.dfa.num_roots && is_extra_allowed(tok)) {
            next_st = 0;
            return true;
        }
        return false;
    }

    /// Builds the 1-bit packed allow mask (n_words = (vocab + 31) / 32) for the current (state, chan, rem_after),
    /// bit-exact with token_allowed.
    void build_allow_mask_u32(uint32_t rem_after, std::vector<uint32_t>& out_u32) const;

    /// Scans `out[first .. emit_a]` (stopping at `max_emit` or any EOS).
    /// On unhit: advances DFA/channel state in O(1) per token with zero GPU overhead.
    /// On hit at `miss`: builds 1-bit allow_mask + optional MthrSpec (CHAN_VIS roots only), invokes
    /// `resample(miss, mask_ptr, n_words, mthr_ptr, new_tok)`, advances state with `new_tok`,
    /// writes `out[miss] = new_tok`, and truncates `emit_a = a = miss`.
    template <typename ResampleFn>
    bool check_window(int32_t* out, int first, int& emit_a, int& a, int max_emit,
                      const std::vector<int64_t>& eos_ids, ResampleFn&& resample, std::string& err) {
        if (!on || !policy) return true;
        const int limit = std::min(emit_a, max_emit - 1);
        int miss = -1;
        uint32_t miss_rem_after = 0;

        for (int i = first; i <= limit; ++i) {
            ++rows_checked;
            if (chan == LangChannel::tool) ++tool_rows;
            else if (chan == LangChannel::think) ++think_rows;
            const int32_t tok_i = out[i];
            const uint32_t rem_after = (uint32_t) std::max(0, max_emit - 1 - i);
            uint16_t nxt_st = state;
            LangChannel nxt_ch = chan;
            uint8_t nxt_u8 = think_utf8;
            if (tok_i < 0 || !token_allowed((uint32_t) tok_i, rem_after, nxt_st, nxt_ch, nxt_u8)) {
                miss = i;
                miss_rem_after = rem_after;
                break;
            }
            ++fast_unhit_rows;
            state = nxt_st;
            chan = nxt_ch;
            think_utf8 = nxt_u8;
            if (std::find(eos_ids.begin(), eos_ids.end(), (int64_t) tok_i) != eos_ids.end()) break;
        }
        if (miss < 0) return true;

        ++masked_hits;
        std::vector<uint32_t> mask_u32;
        build_allow_mask_u32(miss_rem_after, mask_u32);

        basalt::kernels::MthrSpec mthr{};
        const basalt::kernels::MthrSpec* mthr_ptr = nullptr;
        if (chan == LangChannel::vis && mthr_delta > 0.0f && state < policy->dfa.num_roots &&
            !policy->target_script_u32.empty()) {
            mthr.target_bits = policy->target_script_u32.data();
            mthr.visible_bits = visible_bits ? visible_bits->data() : nullptr;
            mthr.target_key = policy->cache_key;
            mthr.delta = mthr_delta;
            mthr.margin = mthr_margin;
            mthr_ptr = &mthr;
        }

        int32_t new_tok = -1;
        if (!resample(miss, mask_u32.data(), mask_u32.size(), mthr_ptr, new_tok)) return false;
        if (new_tok == -2) {
            err = "lang_policy: non-finite logits encountered on protected path";
            return false;
        }
        if (new_tok < 0 || (uint32_t) new_tok >= policy->vocab_size) {
            err = "lang_policy: empty valid token support on protected path";
            return false;
        }
        uint16_t nxt_st = state;
        LangChannel nxt_ch = chan;
        uint8_t nxt_u8 = think_utf8;
        if (!token_allowed((uint32_t) new_tok, miss_rem_after, nxt_st, nxt_ch, nxt_u8)) {
            err = "lang_policy: resampled token violated DFA/channel invariant";
            return false;
        }
        state = nxt_st;
        chan = nxt_ch;
        think_utf8 = nxt_u8;
        out[miss] = new_tok;
        emit_a = miss;
        a = miss;
        return true;
    }
};

}  // namespace basalt::program
