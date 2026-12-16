// src/program/lang_policy.cpp - UTF-8 byte-level DFA language policy compiler/loader + CH_TOOL mask builder.
//
// Core ByteDfa / CompiledPolicy (.q4lp v4 format) adapted from Burntgogi/qwen4-35B-lang-output (Apache-2.0).
#include "basalt/program/lang_policy.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace basalt::program {
namespace q4lp {

ByteDfa ByteDfa::build(const uint8_t* cp_class, uint16_t nr) {
    if (!cp_class || nr < 2 || nr > 4) throw std::invalid_argument("ByteDfa::build");
    ByteDfa d;
    d.num_roots = nr;
    d.root_trans.assign(nr, {});
    for (auto& row : d.root_trans) row.fill(INVALID_STATE);

    struct Hash64 {
        size_t operator()(const std::array<uint16_t, 64>& a) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            for (size_t i = 0; i < 16; ++i) {
                uint64_t w = 0;
                std::memcpy(&w, a.data() + i * 4, sizeof(w));
                h = (h ^ w) * 1099511628211ULL;
            }
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<std::array<uint16_t, 64>, uint16_t, Hash64> intern;
    auto put = [&](const std::array<uint16_t, 64>& row) -> uint16_t {
        if (std::all_of(row.begin(), row.end(), [](uint16_t v) { return v == INVALID_STATE; }))
            return INVALID_STATE;
        if (auto it = intern.find(row); it != intern.end()) return it->second;
        const size_t id = size_t(nr) + d.mid_trans.size();
        if (id >= INVALID_STATE) throw std::runtime_error("state limit exceeded");
        d.mid_trans.push_back(row);
        return intern.emplace(row, static_cast<uint16_t>(id)).first->second;
    };
    auto leaf = [&](uint16_t r, uint32_t base) {
        std::array<uint16_t, 64> row;
        for (uint32_t c = 0; c < 64u; ++c) {
            const uint8_t k = cp_class[base | c];
            row[c] = k ? target_root(r, k, nr) : INVALID_STATE;
        }
        return put(row);
    };

    for (uint32_t cp = 0; cp < 0x80u; ++cp) {
        if (cp_class[cp]) {
            for (uint16_t r = 0; r < nr; ++r) d.root_trans[r][cp] = target_root(r, cp_class[cp], nr);
        }
    }
    for (uint16_t r = 0; r < nr; ++r) {
        for (uint32_t b0 = 0xC2u; b0 <= 0xDFu; ++b0)
            d.root_trans[r][b0] = leaf(r, (b0 & 0x1Fu) << 6);
        for (uint32_t b0 = 0xE0u; b0 <= 0xEFu; ++b0) {
            std::array<uint16_t, 64> r1;
            r1.fill(INVALID_STATE);
            const uint32_t lo = (b0 == 0xE0u) ? 0x20u : 0u;
            const uint32_t hi = (b0 == 0xEDu) ? 0x1Fu : 0x3Fu;
            for (uint32_t c1 = lo; c1 <= hi; ++c1) r1[c1] = leaf(r, ((b0 & 0x0Fu) << 12) | (c1 << 6));
            d.root_trans[r][b0] = put(r1);
        }
        for (uint32_t b0 = 0xF0u; b0 <= 0xF4u; ++b0) {
            std::array<uint16_t, 64> r1;
            r1.fill(INVALID_STATE);
            const uint32_t lo = (b0 == 0xF0u) ? 0x10u : 0u;
            const uint32_t hi = (b0 == 0xF4u) ? 0x0Fu : 0x3Fu;
            for (uint32_t c1 = lo; c1 <= hi; ++c1) {
                std::array<uint16_t, 64> r2;
                r2.fill(INVALID_STATE);
                for (uint32_t c2 = 0; c2 < 64u; ++c2)
                    r2[c2] = leaf(r, ((b0 & 0x07u) << 18) | (c1 << 12) | (c2 << 6));
                r1[c1] = put(r2);
            }
            d.root_trans[r][b0] = put(r1);
        }
    }
    d.num_states = static_cast<uint16_t>(size_t(nr) + d.mid_trans.size());
    return d;
}

static void populate_target_u32(CompiledPolicy& p) {
    const size_t n_words32 = ((size_t) p.vocab_size + 31u) / 32u;
    p.target_script_u32.assign(n_words32, 0u);
    const size_t copy_bytes = std::min(p.target_script_bits.size() * sizeof(uint64_t),
                                       n_words32 * sizeof(uint32_t));
    if (copy_bytes) std::memcpy(p.target_script_u32.data(), p.target_script_bits.data(), copy_bytes);
    uint64_t h = 14695981039346656037ULL ^ uint64_t(p.vocab_size);
    for (uint32_t w : p.target_script_u32) h = (h ^ uint64_t(w)) * 1099511628211ULL;
    p.cache_key = h ? h : 1ULL;
}

CompiledPolicy CompiledPolicy::compile(const ByteDfa& dfa_in, uint32_t V, const uint32_t* offs,
                                       const uint8_t* bytes, const uint8_t* types,
                                       const uint32_t* eos, uint32_t eos_n) {
    if (!V || V > 0x3FFFFFFFu || !offs || !types || !eos || !eos_n)
        throw std::invalid_argument("compile: invalid args");
    for (uint32_t t = 0; t < V; ++t) {
        if (offs[t] > offs[t + 1]) throw std::invalid_argument("compile: non-monotonic offsets");
    }
    if (offs[V] > 0 && !bytes) throw std::invalid_argument("compile: null token bytes");

    CompiledPolicy p;
    p.dfa = dfa_in;
    p.vocab_size = V;
    p.bit_words = uint32_t((uint64_t(V) + 63ULL) >> 6);
    p.tok_offsets.assign(offs, offs + V + 1);
    if (offs[V] > 0) p.tok_bytes.assign(bytes, bytes + offs[V]);
    p.tok_types.assign(types, types + V);
    p.is_eos_flag.assign(V, 0);
    p.eos_ids.assign(eos, eos + eos_n);
    std::sort(p.eos_ids.begin(), p.eos_ids.end());
    p.eos_ids.erase(std::unique(p.eos_ids.begin(), p.eos_ids.end()), p.eos_ids.end());
    for (uint32_t eid : p.eos_ids) {
        if (eid >= V) throw std::invalid_argument("bad EOS");
        p.is_eos_flag[eid] = 1;
    }

    const uint16_t nr = p.dfa.num_roots;
    const uint16_t ns = p.dfa.num_states;
    std::vector<uint32_t> root_toks, cont_toks;
    root_toks.reserve(V);
    cont_toks.reserve(256);
    for (uint32_t t = 0; t < V; ++t) {
        if ((types[t] != 1 && types[t] != 6) || offs[t + 1] <= offs[t]) continue;
        const uint8_t b0 = bytes[offs[t]];
        ((b0 >= 0x80u && b0 < 0xC0u) ? cont_toks : root_toks).push_back(t);
    }
    p.cont_token_count = static_cast<uint32_t>(cont_toks.size());

    const uint32_t n_mid = ns - nr;
    std::vector<std::vector<Edge>> raw_mid(n_mid);
    std::vector<std::vector<uint16_t>> rev(ns);
    for (uint32_t m = 0; m < n_mid; ++m) {
        const uint16_t st = static_cast<uint16_t>(nr + m);
        for (uint32_t t : cont_toks) {
            const uint16_t nxt = p.dfa.step_bytes(st, bytes + offs[t], offs[t + 1] - offs[t]);
            if (nxt != INVALID_STATE) {
                raw_mid[m].push_back({t, nxt, 0});
                rev[nxt].push_back(st);
            }
        }
    }

    p.closing_distance.assign(ns, DIST_INF);
    std::queue<uint16_t> q;
    for (uint16_t r = 0; r < nr; ++r) {
        p.closing_distance[r] = 0;
        q.push(r);
    }
    while (!q.empty()) {
        const uint16_t cur = q.front();
        q.pop();
        const uint16_t nd = static_cast<uint16_t>(p.closing_distance[cur] + 1);
        for (uint16_t prev : rev[cur]) {
            if (p.closing_distance[prev] == DIST_INF) {
                p.closing_distance[prev] = nd;
                p.max_closing_dist = std::max(p.max_closing_dist, nd);
                q.push(prev);
            }
        }
    }

    p.mid_offs.assign(n_mid + 1, 0);
    for (uint32_t m = 0; m < n_mid; ++m) {
        p.mid_offs[m] = static_cast<uint32_t>(p.mid_edges.size());
        if (p.closing_distance[nr + m] == DIST_INF) continue;
        for (const Edge& e : raw_mid[m]) {
            if (const uint16_t d = p.closing_distance[e.next]; d != DIST_INF)
                p.mid_edges.push_back({e.token, e.next, d});
        }
    }
    p.mid_offs[n_mid] = static_cast<uint32_t>(p.mid_edges.size());

    p.root_complete_bits.assign(size_t(nr) * p.bit_words, 0ULL);
    p.target_script_bits.assign(p.bit_words, 0ULL);
    p.root_partial_offs.assign(nr + 1, 0);
    std::vector<uint16_t> r0_next(root_toks.size(), INVALID_STATE);
    uint64_t* bits0 = p.root_complete_bits.data();
    for (size_t i = 0; i < root_toks.size(); ++i) {
        const uint32_t t = root_toks[i];
        const uint8_t* ptr = bytes + offs[t];
        const size_t len = offs[t + 1] - offs[t];
        const uint16_t nxt = p.dfa.step_bytes(0, ptr, len);
        r0_next[i] = nxt;
        if (nxt < nr) {
            bits0[t >> 6] |= 1ULL << (t & 63u);
            if (is_hangul_or_non_ascii_target(ptr, len))
                p.target_script_bits[t >> 6] |= 1ULL << (t & 63u);
        } else if (nxt != INVALID_STATE && p.closing_distance[nxt] != DIST_INF) {
            p.root_partial_edges.push_back({t, nxt, p.closing_distance[nxt]});
        }
    }
    p.root_partial_offs[1] = static_cast<uint32_t>(p.root_partial_edges.size());

    for (uint16_t r = 1; r < nr; ++r) {
        uint64_t* bitsr = p.root_complete_bits.data() + size_t(r) * p.bit_words;
        std::memcpy(bitsr, bits0, size_t(p.bit_words) * sizeof(uint64_t));
        std::array<uint8_t, 256> diff{};
        for (uint32_t b = 0; b < 256u; ++b) diff[b] = p.dfa.root_trans[r][b] != p.dfa.root_trans[0][b];
        for (size_t i = 0; i < root_toks.size(); ++i) {
            const uint32_t t = root_toks[i];
            const uint16_t nxt = diff[bytes[offs[t]]]
                ? p.dfa.step_bytes(r, bytes + offs[t], offs[t + 1] - offs[t])
                : r0_next[i];
            if (diff[bytes[offs[t]]]) {
                bitsr[t >> 6] &= ~(1ULL << (t & 63u));
                if (nxt < nr) bitsr[t >> 6] |= 1ULL << (t & 63u);
            }
            if (nxt >= nr && nxt != INVALID_STATE && p.closing_distance[nxt] != DIST_INF)
                p.root_partial_edges.push_back({t, nxt, p.closing_distance[nxt]});
        }
        p.root_partial_offs[r + 1] = static_cast<uint32_t>(p.root_partial_edges.size());
    }
    for (uint16_t r = 0; r < nr; ++r) {
        for (uint32_t eid : p.eos_ids)
            p.root_complete_bits[size_t(r) * p.bit_words + (eid >> 6)] |= 1ULL << (eid & 63u);
    }
    populate_target_u32(p);
    return p;
}

std::vector<uint8_t> CompiledPolicy::serialize() const {
    std::vector<uint8_t> buf;
    auto put = [&](const void* ptr, size_t n) {
        if (!n) return;
        const auto* b = static_cast<const uint8_t*>(ptr);
        buf.insert(buf.end(), b, b + n);
    };
    const char magic[8] = {'Q', '4', 'L', 'P', '\x04', '\x00', '\x00', '\x00'};
    const uint32_t hdr32[6] = {
        vocab_size, uint32_t(eos_ids.size()), uint32_t(root_partial_edges.size()),
        uint32_t(mid_edges.size()), uint32_t(tok_bytes.size()), cont_token_count,
    };
    const uint16_t hdr16[4] = {dfa.num_roots, dfa.num_states, max_closing_dist, 0};
    put(magic, 8);
    put(hdr32, sizeof(hdr32));
    put(hdr16, sizeof(hdr16));
    put(eos_ids.data(), eos_ids.size() * 4);
    put(closing_distance.data(), closing_distance.size() * 2);
    for (const auto& row : dfa.root_trans) put(row.data(), 512);
    for (const auto& row : dfa.mid_trans) put(row.data(), 128);
    put(root_complete_bits.data(), root_complete_bits.size() * 8);
    put(target_script_bits.data(), target_script_bits.size() * 8);
    put(root_partial_offs.data(), root_partial_offs.size() * 4);
    put(root_partial_edges.data(), root_partial_edges.size() * sizeof(Edge));
    put(mid_offs.data(), mid_offs.size() * 4);
    put(mid_edges.data(), mid_edges.size() * sizeof(Edge));
    put(tok_offsets.data(), tok_offsets.size() * 4);
    put(tok_bytes.data(), tok_bytes.size());
    put(tok_types.data(), tok_types.size());
    uint64_t csum = 14695981039346656037ULL;
    for (uint8_t b : buf) csum = (csum ^ b) * 1099511628211ULL;
    put(&csum, sizeof(csum));
    return buf;
}

CompiledPolicy CompiledPolicy::deserialize(const uint8_t* data, size_t len) {
    // Validates every section, offset, edge and bitset padding before allocating (qwen4-35B-lang-output v0.3.1+).
    constexpr size_t header_bytes = 40, checksum_bytes = 8;
    if (!data || len < header_bytes + checksum_bytes || len > MAX_Q4LP_BLOB_BYTES)
        throw std::invalid_argument("invalid Q4LP blob size");
    if (std::memcmp(data, "Q4LP\x04\x00\x00\x00", 8) != 0) throw std::invalid_argument("bad Q4LP magic");

    // Q4LP sections are packed and may be unaligned.
    auto read = [](const uint8_t* src, auto value) {
        std::memcpy(&value, src, sizeof(value));
        return value;
    };
    const uint32_t vocab = read(data + 8, uint32_t{});
    const uint32_t eos_n = read(data + 12, uint32_t{});
    const uint32_t rpe_n = read(data + 16, uint32_t{});
    const uint32_t me_n = read(data + 20, uint32_t{});
    const uint32_t tok_n = read(data + 24, uint32_t{});
    const uint32_t cont_n = read(data + 28, uint32_t{});
    const uint16_t roots = read(data + 32, uint16_t{});
    const uint16_t states = read(data + 34, uint16_t{});
    const uint16_t max_dist = read(data + 36, uint16_t{});
    if (vocab == 0 || vocab > MAX_Q4LP_VOCAB || eos_n == 0 || eos_n > vocab || rpe_n > MAX_Q4LP_EDGES ||
        me_n > MAX_Q4LP_EDGES || tok_n > MAX_Q4LP_TOK_BYTES || cont_n > vocab || roots < 2 || roots > 4 ||
        states < roots || states >= INVALID_STATE || read(data + 38, uint16_t{}) != 0)
        throw std::invalid_argument("invalid Q4LP header");

    const uint32_t words = uint32_t((uint64_t(vocab) + 63) / 64);
    const uint32_t mids = states - roots;
    const size_t payload_len = len - checksum_bytes;
    size_t pos = header_bytes;
    auto section = [&](uint64_t count, size_t width) {
        // Check the product against the remaining payload before advancing.
        if (count > (payload_len - pos) / width) throw std::invalid_argument("truncated Q4LP section");
        const uint8_t* start = data + pos;
        pos += size_t(count) * width;
        return start;
    };
    const auto* eos = section(eos_n, 4);
    const auto* distances = section(states, 2);
    const auto* root_trans = section(roots, 512);
    const auto* mid_trans = section(mids, 128);
    const auto* root_bits = section(uint64_t(roots) * words, 8);
    const auto* target_bits = section(words, 8);
    const auto* root_offs = section(roots + 1, 4);
    const auto* root_edges = section(rpe_n, sizeof(Edge));
    const auto* mid_offs_p = section(mids + 1, 4);
    const auto* mid_edges_p = section(me_n, sizeof(Edge));
    const auto* token_offs = section(uint64_t(vocab) + 1, 4);
    const auto* token_bytes = section(tok_n, 1);
    const auto* types = section(vocab, 1);
    if (pos != payload_len) throw std::invalid_argument("trailing Q4LP bytes");

    uint64_t checksum = 14695981039346656037ULL;
    for (size_t i = 0; i < payload_len; ++i) checksum = (checksum ^ data[i]) * 1099511628211ULL;
    if (checksum != read(data + payload_len, uint64_t{})) throw std::invalid_argument("Q4LP checksum mismatch");

    uint32_t prev_eos = 0;
    for (uint32_t i = 0; i < eos_n; ++i) {
        const auto id = read(eos + size_t(i) * 4, uint32_t{});
        if (id >= vocab || (i != 0 && id <= prev_eos) || (types[id] != 3 && types[id] != 4))
            throw std::invalid_argument("invalid, unordered, or duplicate Q4LP EOS id");
        prev_eos = id;
    }
    for (uint16_t r = 0; r < roots; ++r)
        if (read(distances + size_t(r) * 2, uint16_t{}) != 0)
            throw std::invalid_argument("invalid Q4LP root closing distance");

    auto check_transitions = [&](const uint8_t* trans, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            const auto dst = read(trans + i * 2, uint16_t{});
            if (dst != INVALID_STATE && dst >= states) throw std::invalid_argument("Q4LP transition state out of range");
        }
    };
    check_transitions(root_trans, size_t(roots) * 256);
    check_transitions(mid_trans, size_t(mids) * 64);

    const uint32_t tail = vocab % 64;
    if (tail != 0) {
        for (uint16_t r = 0; r < roots; ++r)
            if (read(root_bits + (size_t(r + 1) * words - 1) * 8, uint64_t{}) >> tail)
                throw std::invalid_argument("non-zero Q4LP root bitset padding");
        if (read(target_bits + size_t(words - 1) * 8, uint64_t{}) >> tail)
            throw std::invalid_argument("non-zero Q4LP target bitset padding");
    }

    auto check_offsets = [&](const uint8_t* offs, uint32_t rows, uint32_t end) {
        if (read(offs, uint32_t{}) != 0 || read(offs + size_t(rows) * 4, uint32_t{}) != end)
            throw std::invalid_argument("invalid Q4LP offset endpoints");
        uint32_t prev = 0;
        for (uint32_t i = 1; i <= rows; ++i) {
            const auto offset = read(offs + size_t(i) * 4, uint32_t{});
            if (offset < prev || offset > end) throw std::invalid_argument("invalid Q4LP offset");
            prev = offset;
        }
    };
    check_offsets(root_offs, roots, rpe_n);
    check_offsets(mid_offs_p, mids, me_n);
    check_offsets(token_offs, vocab, tok_n);

    auto check_edges = [&](const uint8_t* offs, const uint8_t* edges, uint32_t rows, uint16_t min_next) {
        uint32_t start = 0;
        for (uint32_t s = 0; s < rows; ++s) {
            const auto end = read(offs + size_t(s + 1) * 4, uint32_t{});
            uint32_t prev_token = 0;
            for (uint32_t i = start; i < end; ++i) {
                const auto edge = read(edges + size_t(i) * sizeof(Edge), Edge{});
                if (edge.token >= vocab || edge.next < min_next || edge.next >= states || edge.dist == DIST_INF ||
                    edge.dist != read(distances + size_t(edge.next) * 2, uint16_t{}) ||
                    (i != start && edge.token <= prev_token))
                    throw std::invalid_argument("invalid or unordered Q4LP edge");
                prev_token = edge.token;
            }
            start = end;
        }
    };
    check_edges(root_offs, root_edges, roots, roots);
    check_edges(mid_offs_p, mid_edges_p, mids, 0);

    // Allocate only after validating every section and index in the blob.
    CompiledPolicy p;
    p.vocab_size = vocab;
    p.bit_words = words;
    p.cont_token_count = cont_n;
    p.dfa.num_roots = roots;
    p.dfa.num_states = states;
    p.max_closing_dist = max_dist;
    auto copy = [](auto& dst, const uint8_t* src, size_t count) {
        dst.resize(count);
        if (count != 0) std::memcpy(dst.data(), src, count * sizeof(dst[0]));
    };
    copy(p.eos_ids, eos, eos_n);
    p.is_eos_flag.assign(vocab, 0);
    for (uint32_t id : p.eos_ids) p.is_eos_flag[id] = 1;
    copy(p.closing_distance, distances, states);
    copy(p.dfa.root_trans, root_trans, roots);
    copy(p.dfa.mid_trans, mid_trans, mids);
    copy(p.root_complete_bits, root_bits, size_t(roots) * words);
    copy(p.target_script_bits, target_bits, words);
    copy(p.root_partial_offs, root_offs, roots + 1);
    copy(p.root_partial_edges, root_edges, rpe_n);
    copy(p.mid_offs, mid_offs_p, mids + 1);
    copy(p.mid_edges, mid_edges_p, me_n);
    copy(p.tok_offsets, token_offs, size_t(vocab) + 1);
    copy(p.tok_bytes, token_bytes, tok_n);
    copy(p.tok_types, types, vocab);
    populate_target_u32(p);
    return p;
}

}  // namespace q4lp

size_t LangPolicyBank::load_dir(const std::string& dir, uint32_t expected_vocab, std::string& err) {
    policies_.clear();
    err.clear();
    if (dir.empty()) return 0;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        err = "lang-policy-dir is not a directory: " + dir;
        return 0;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file()) continue;
        const auto& path = entry.path();
        if (path.extension() != ".q4lp") continue;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "cannot open " + path.string();
            return 0;
        }
        const auto sz = f.tellg();
        if (sz <= 0) {
            err = "empty q4lp file: " + path.string();
            return 0;
        }
        if (static_cast<uint64_t>(sz) > q4lp::MAX_Q4LP_BLOB_BYTES) {   // refuse before allocating
            err = "q4lp file too large: " + path.string();
            return 0;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
            err = "failed reading " + path.string();
            return 0;
        }
        try {
            auto pol = std::make_shared<q4lp::CompiledPolicy>(
                q4lp::CompiledPolicy::deserialize(buf.data(), buf.size()));
            if (expected_vocab != 0 && pol->vocab_size != expected_vocab) {
                err = path.filename().string() + ": vocab_size mismatch (" +
                      std::to_string(pol->vocab_size) + " vs " + std::to_string(expected_vocab) + ")";
                return 0;
            }
            policies_.emplace(path.stem().string(), std::move(pol));
        } catch (const std::exception& ex) {
            err = path.filename().string() + ": " + ex.what();
            return 0;
        }
    }
    return policies_.size();
}

std::shared_ptr<const q4lp::CompiledPolicy> LangPolicyBank::get(const std::string& profile) const {
    auto it = policies_.find(profile);
    return it == policies_.end() ? nullptr : it->second;
}

std::vector<std::string> LangPolicyBank::profile_names() const {
    std::vector<std::string> names;
    names.reserve(policies_.size());
    for (const auto& kv : policies_) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    return names;
}

void parse_lang_allow_csv(const std::string& csv, uint32_t vocab_size, std::vector<uint32_t>& out) {
    out.clear();
    size_t pos = 0;
    while (pos < csv.size() && out.size() < 64) {
        const size_t comma = csv.find(',', pos);
        const std::string part = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!part.empty()) {
            char* endp = nullptr;
            const unsigned long val = std::strtoul(part.c_str(), &endp, 10);
            if (endp != part.c_str() && *endp == '\0' && val < vocab_size)
                out.push_back(static_cast<uint32_t>(val));
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

namespace {

/// Splits a comma list of 2..max_fields unsigned decimals; false on an empty or non-numeric field.
bool parse_id_fields(const std::string& csv, size_t max_fields, std::vector<unsigned long>& vals) noexcept {
    vals.clear();
    size_t pos = 0;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string part = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (part.empty()) return false;
        char* endp = nullptr;
        const unsigned long v = std::strtoul(part.c_str(), &endp, 10);
        if (endp == part.c_str() || *endp != '\0') return false;
        vals.push_back(v);
        if (comma == std::string::npos) break;
        pos = comma + 1;
        if (vals.size() >= max_fields) return false;
    }
    return vals.size() >= 2 && vals.size() <= max_fields;
}

}  // namespace

bool parse_lang_tool_csv(const std::string& csv, uint32_t vocab_size, LangToolTokens& out) noexcept {
    out = LangToolTokens{};
    std::vector<unsigned long> vals;
    if (!parse_id_fields(csv, 3, vals)) return false;
    if (vals[0] >= vocab_size || vals[1] >= vocab_size || vals[0] == vals[1]) return false;
    if (vals.size() == 3 && vals[2] > 1ul) return false;
    out.open_id = static_cast<uint32_t>(vals[0]);
    out.close_id = static_cast<uint32_t>(vals[1]);
    out.protect_body = vals.size() == 3 && vals[2] == 1ul;
    return true;
}

bool parse_lang_think_csv(const std::string& csv, uint32_t vocab_size, LangThinkTokens& out,
                          bool& start_in_think) noexcept {
    out = LangThinkTokens{};
    start_in_think = false;
    std::vector<unsigned long> vals;
    if (!parse_id_fields(csv, 6, vals)) return false;
    if (vals[0] >= vocab_size || vals[1] >= vocab_size || vals[0] == vals[1]) return false;
    for (size_t i = 3; i < vals.size(); ++i)
        if (vals[i] != 0ul) return false;   // retired fields (min_vis/allow_tool/allow_eos) are refused
    out.open_id = static_cast<uint32_t>(vals[0]);
    out.close_id = static_cast<uint32_t>(vals[1]);
    start_in_think = vals.size() >= 3 && vals[2] != 0ul;
    return true;
}

void sanitize_lang_channels(const q4lp::CompiledPolicy& pol, LangToolTokens& tool, LangThinkTokens& think) noexcept {
    auto bad = [&](uint32_t open_id, uint32_t close_id) {
        return open_id >= pol.vocab_size || close_id >= pol.vocab_size || open_id == close_id ||
               pol.is_eos_flag[open_id] || pol.is_eos_flag[close_id];
    };
    if (tool.enabled() && bad(tool.open_id, tool.close_id)) tool = LangToolTokens{};
    if (think.enabled() && bad(think.open_id, think.close_id)) think = LangThinkTokens{};
    if (tool.enabled() && think.enabled() &&
        (think.open_id == tool.open_id || think.open_id == tool.close_id || think.close_id == tool.open_id ||
         think.close_id == tool.close_id))
        think = LangThinkTokens{};
}

std::shared_ptr<const ThinkUtf8Tables> think_utf8_tables(const q4lp::CompiledPolicy& pol, const LangToolTokens& tool,
                                                         const LangThinkTokens& think) {
    uint64_t key = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(&pol);
    key = (key ^ (uint64_t(tool.open_id) + 0x517cc1b727220a95ULL)) * 1099511628211ULL;
    key = (key ^ (uint64_t(tool.close_id) + 0x9e3779b97f4a7c15ULL)) * 1099511628211ULL;
    key = (key ^ (uint64_t(think.open_id) + 0x2545f4914f6cdd1dULL)) * 1099511628211ULL;
    key = (key ^ (uint64_t(think.close_id) + 0x94d049bb133111ebULL)) * 1099511628211ULL;

    static std::mutex mu;
    static std::unordered_map<uint64_t, std::shared_ptr<const ThinkUtf8Tables>> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }

    auto tbl = std::make_shared<ThinkUtf8Tables>();
    tbl->root_complete_bits.assign(pol.bit_words, 0ULL);
    for (int st = 0; st < 8; ++st) tbl->min_close_tokens[st] = (st == 0) ? 0u : q4lp::DIST_INF;

    if (think.enabled()) {
        auto is_ctrl = [&](uint32_t t) noexcept {
            if (pol.is_eos_flag[t]) return true;
            if (t == think.open_id || t == think.close_id) return true;
            return tool.enabled() && (t == tool.open_id || t == tool.close_id);
        };
        std::vector<uint32_t> cont_toks;
        std::vector<std::pair<uint32_t, uint8_t>> root_partials;
        for (uint32_t t = 0; t < pol.vocab_size; ++t) {
            if (is_ctrl(t) || !is_visible_text_token(pol, t)) continue;
            const uint32_t b0 = pol.tok_offsets[t];
            const size_t blen = size_t(pol.tok_offsets[t + 1] - b0);
            const uint8_t first_b = pol.tok_bytes[b0];
            if (first_b >= 0x80u && first_b <= 0xBFu) cont_toks.push_back(t);
            const uint8_t ns = utf8_step_bytes(UTF8_ST_ROOT, pol.tok_bytes.data() + b0, blen);
            if (ns == UTF8_ST_ROOT) tbl->root_complete_bits[t >> 6] |= 1ULL << (t & 63u);
            else if (ns < 8u) root_partials.emplace_back(t, ns);
        }
        for (int iter = 0; iter < 7; ++iter) {
            bool changed = false;
            for (uint32_t t : cont_toks) {
                const uint32_t b0 = pol.tok_offsets[t];
                const uint8_t* ptr = pol.tok_bytes.data() + b0;
                const size_t blen = size_t(pol.tok_offsets[t + 1] - b0);
                for (uint8_t st = 1; st < 8; ++st) {
                    const uint8_t ns = utf8_step_bytes(st, ptr, blen);
                    if (ns < 8u && tbl->min_close_tokens[ns] != q4lp::DIST_INF) {
                        const uint16_t cand = uint16_t(tbl->min_close_tokens[ns] + 1u);
                        if (cand < tbl->min_close_tokens[st]) {
                            tbl->min_close_tokens[st] = cand;
                            changed = true;
                        }
                    }
                }
            }
            if (!changed) break;
        }
        for (const auto& [t, ns] : root_partials)
            if (tbl->min_close_tokens[ns] != q4lp::DIST_INF)
                tbl->root_partial_edges.push_back(ThinkUtf8Edge{t, ns, tbl->min_close_tokens[ns]});
        for (uint32_t t : cont_toks) {
            const uint32_t b0 = pol.tok_offsets[t];
            const uint8_t* ptr = pol.tok_bytes.data() + b0;
            const size_t blen = size_t(pol.tok_offsets[t + 1] - b0);
            for (uint8_t st = 1; st < 8; ++st) {
                const uint8_t ns = utf8_step_bytes(st, ptr, blen);
                if (ns < 8u && tbl->min_close_tokens[ns] != q4lp::DIST_INF)
                    tbl->mid_edges[st].push_back(ThinkUtf8Edge{t, ns, tbl->min_close_tokens[ns]});
            }
        }
    }

    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() >= 64) cache.clear();   // callers hold shared_ptr copies
    cache.emplace(key, tbl);
    return tbl;
}

std::shared_ptr<const std::vector<uint32_t>> visible_text_bits_u32(const q4lp::CompiledPolicy& pol) {
    const uint64_t key = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(&pol);
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint32_t>>> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }
    auto bits = std::make_shared<std::vector<uint32_t>>(((size_t) pol.vocab_size + 31u) / 32u, 0u);
    for (uint32_t t = 0; t < pol.vocab_size; ++t)
        if (is_visible_text_token(pol, t)) (*bits)[t >> 5] |= 1u << (t & 31u);
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() >= 64) cache.clear();
    cache.emplace(key, bits);
    return bits;
}

LangChannel detect_turn_initial_channel(const int64_t* ids, size_t n, const LangToolTokens& tool,
                                        const LangThinkTokens& think, int64_t turn_start_tok) noexcept {
    LangChannel chan = LangChannel::vis;
    if (ids == nullptr || n == 0) return chan;
    size_t start = 0;
    if (turn_start_tok >= 0) {
        for (size_t i = n; i > 0; --i) {
            if (ids[i - 1] == turn_start_tok) {
                start = i;
                break;
            }
        }
    }
    for (size_t i = start; i < n; ++i) {
        if (ids[i] < 0) continue;
        const uint32_t t = (uint32_t) ids[i];
        if (chan == LangChannel::vis) {
            if (think.enabled() && t == think.open_id) chan = LangChannel::think;
            else if (tool.enabled() && t == tool.open_id) chan = LangChannel::tool;
        } else if (chan == LangChannel::think) {
            if (t == think.close_id) chan = LangChannel::vis;
        } else if (t == tool.close_id) {
            chan = LangChannel::vis;
        }
    }
    return chan;
}

namespace {

/// The passthrough CH_TOOL mask at rem_after >= 1 (never reused for a protected body).
std::shared_ptr<const std::vector<uint32_t>> cached_tool_full_mask_u32(const q4lp::CompiledPolicy& pol,
                                                                       const LangToolTokens& tool,
                                                                       const LangThinkTokens& think) {
    uint64_t key = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(&pol);
    key = (key ^ uint64_t(tool.open_id)) * 1099511628211ULL;
    key = (key ^ uint64_t(tool.close_id)) * 1099511628211ULL;
    key = (key ^ uint64_t(think.enabled() ? think.open_id : UINT32_MAX)) * 1099511628211ULL;
    key = (key ^ uint64_t(think.enabled() ? think.close_id : UINT32_MAX)) * 1099511628211ULL;
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint32_t>>> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }
    auto mask = std::make_shared<std::vector<uint32_t>>(((size_t) pol.vocab_size + 31u) / 32u, 0u);
    for (uint32_t t = 0; t < pol.vocab_size; ++t)
        if (is_lang_tool_token_allowed(pol, tool, think, t, 1u)) (*mask)[t >> 5] |= 1u << (t & 31u);
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() >= 64) cache.clear();
    cache.emplace(key, mask);
    return mask;
}

inline void set_bit64(std::vector<uint64_t>& b, uint32_t t, bool on) noexcept {
    if (on) b[t >> 6] |= 1ULL << (t & 63u);
    else b[t >> 6] &= ~(1ULL << (t & 63u));
}

}  // namespace

void LangPolicyGuard::build_allow_mask_u32(uint32_t rem_after, std::vector<uint32_t>& out_u32) const {
    const auto& pol = *policy;
    const size_t n_words32 = ((size_t) pol.vocab_size + 31u) / 32u;
    if (chan == LangChannel::tool && tool.enabled() && !tool.protect_body) {
        if (rem_after == 0u) {
            out_u32.assign(n_words32, 0u);
            out_u32[tool.close_id >> 5] |= 1u << (tool.close_id & 31u);
        } else {
            out_u32 = *cached_tool_full_mask_u32(pol, tool, think);
        }
        return;
    }
    std::vector<uint64_t> bits64(pol.bit_words, 0ULL);
    const bool at_root = state < pol.dfa.num_roots;
    if (chan == LangChannel::tool) {
        if (tool.enabled()) {   // protected body: the DFA with one token kept for the closer, no EOS or controls
            if (rem_after >= 1u) {
                pol.fill_valid_bitset(state, rem_after - 1u, bits64.data());
                for (uint32_t eid : pol.eos_ids) set_bit64(bits64, eid, false);
                set_bit64(bits64, tool.open_id, false);
                if (think.enabled()) {
                    set_bit64(bits64, think.open_id, false);
                    set_bit64(bits64, think.close_id, false);
                }
            }
            set_bit64(bits64, tool.close_id, at_root);
        }
    } else if (chan == LangChannel::think) {
        if (think.enabled() && think_tables) {
            const auto& tbl = *think_tables;
            if (think_utf8 == UTF8_ST_ROOT) {
                std::memcpy(bits64.data(), tbl.root_complete_bits.data(), bits64.size() * sizeof(uint64_t));
                for (const auto& pe : tbl.root_partial_edges)
                    if (rem_after >= uint32_t(pe.close_cost)) set_bit64(bits64, pe.tok, true);
                set_bit64(bits64, think.close_id, true);
            } else if (think_utf8 < 8u) {
                for (const auto& me : tbl.mid_edges[think_utf8])
                    if (rem_after >= uint32_t(me.close_cost)) set_bit64(bits64, me.tok, true);
            }
        }
    } else {
        pol.fill_valid_bitset(state, rem_after, bits64.data());
        if (at_root)
            for (uint32_t t : extra_allow) set_bit64(bits64, t, true);
        if (tool.enabled()) {
            set_bit64(bits64, tool.open_id, at_root && rem_after >= 1u);
            set_bit64(bits64, tool.close_id, false);
        }
        if (think.enabled()) {
            set_bit64(bits64, think.open_id, at_root && rem_after >= 1u);
            set_bit64(bits64, think.close_id, false);
        }
    }
    out_u32.assign(n_words32, 0u);
    const size_t copy_bytes = std::min(bits64.size() * sizeof(uint64_t), n_words32 * sizeof(uint32_t));
    if (copy_bytes) std::memcpy(out_u32.data(), bits64.data(), copy_bytes);
}

}  // namespace basalt::program
