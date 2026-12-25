// examples/muse-16gb-256k/quant_dflash.cpp
// Cleanroom standalone GGUF re-quantizer for DFlash-2 draft experiments (Q4_K_M -> Q3_K / Q2_K_hybrid / Q2_K_all).
// Uses Strata's own glimmer_host_dequant.hpp to decode source tensors and verifies round-trip RMSE.
#define _CRT_SECURE_NO_WARNINGS
#include "../../engine/src/glimmer/glimmer_host_dequant.hpp"

#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <atomic>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using strata::glimmer::dequant_row;
using strata::glimmer::fp16_bits_to_f32;

static uint16_t f32_to_fp16_bits(float f) {
    if (!std::isfinite(f)) return 0u;
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t res = (mant + half_bit) >> shift;
        return static_cast<uint16_t>(sign | res);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu); // clamp finite max
    uint32_t res = (mant + 0x00001000u) >> 13;
    if (res >= 0x400u) {
        res = 0;
        if (++exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | res);
}

static void wr_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

// L2-refined Q2_K block quantizer (256 floats -> 84 bytes, exact inverse of glimmer_host_dequant.hpp case 10)
static void quantize_block_q2_k(const float* x, uint8_t* dst) {
    std::memset(dst, 0, 84);
    float sub_d[16], sub_m[16];
    float max_d = 0.0f, max_m = 0.0f;

    for (int j = 0; j < 16; ++j) {
        const float* xj = x + j * 16;
        float lo = xj[0], hi = xj[0];
        for (int i = 1; i < 16; ++i) {
            if (xj[i] < lo) lo = xj[i];
            if (xj[i] > hi) hi = xj[i];
        }
        if (lo > 0.0f) lo = 0.0f;
        float d = (hi - lo) / 3.0f;
        float m = -lo; // >= 0
        if (d > 1e-12f) {
            // 3 iterations of alternating L2 refinement (fix q -> closed-form affine (d, lo))
            for (int it = 0; it < 3; ++it) {
                float inv_d = 1.0f / d;
                float sq = 0.0f, sq2 = 0.0f, sx = 0.0f, sxq = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    int q = static_cast<int>(std::lrintf((xj[i] + m) * inv_d));
                    q = std::clamp(q, 0, 3);
                    float fq = static_cast<float>(q);
                    sq += fq;
                    sq2 += fq * fq;
                    sx += xj[i];
                    sxq += xj[i] * fq;
                }
                float det = 16.0f * sq2 - sq * sq;
                if (det > 1e-6f) {
                    float new_d = (16.0f * sxq - sq * sx) / det;
                    float new_lo = (sq2 * sx - sq * sxq) / det;
                    if (new_lo > 0.0f) {
                        new_lo = 0.0f;
                        new_d = (sq2 > 1e-6f) ? (sxq / sq2) : d;
                    }
                    if (new_d > 1e-12f) {
                        d = new_d;
                        m = -new_lo;
                    }
                }
            }
        }
        sub_d[j] = std::max(0.0f, d);
        sub_m[j] = std::max(0.0f, m);
        if (sub_d[j] > max_d) max_d = sub_d[j];
        if (sub_m[j] > max_m) max_m = sub_m[j];
    }

    const uint16_t d_bits = f32_to_fp16_bits(max_d / 15.0f);
    const uint16_t dm_bits = f32_to_fp16_bits(max_m / 15.0f);
    const float d_all = fp16_bits_to_f32(d_bits);
    const float dm_all = fp16_bits_to_f32(dm_bits);
    wr_u16_le(dst + 80, d_bits);
    wr_u16_le(dst + 82, dm_bits);

    uint8_t* sc = dst;
    uint8_t* qs = dst + 16;
    uint8_t qvals[256];

    for (int j = 0; j < 16; ++j) {
        int ls = (d_all > 0.0f) ? std::clamp(static_cast<int>(std::lrintf(sub_d[j] / d_all)), 0, 15) : 0;
        int lm = (dm_all > 0.0f) ? std::clamp(static_cast<int>(std::lrintf(sub_m[j] / dm_all)), 0, 15) : 0;
        sc[j] = static_cast<uint8_t>((ls & 0x0Fu) | ((lm & 0x0Fu) << 4));
        const float dj = d_all * static_cast<float>(ls);
        const float mj = dm_all * static_cast<float>(lm);
        const float inv_dj = (dj > 0.0f) ? (1.0f / dj) : 0.0f;
        const float* xj = x + j * 16;
        for (int i = 0; i < 16; ++i) {
            int q = (dj > 0.0f) ? std::clamp(static_cast<int>(std::lrintf((xj[i] + mj) * inv_dj)), 0, 3) : 0;
            qvals[j * 16 + i] = static_cast<uint8_t>(q);
        }
    }

    // Pack qs[64] in exact dequant order:
    // for half in 0..1: for sh in 0,2,4,6: first 16 -> qs[0..15], next 16 -> qs[16..31]; qs += 32
    int idx = 0;
    for (int half = 0; half < 2; ++half) {
        uint8_t* qh = qs + half * 32;
        for (int sh = 0; sh < 8; sh += 2) {
            for (int l = 0; l < 16; ++l) qh[l]      |= static_cast<uint8_t>(qvals[idx++] << sh);
            for (int l = 0; l < 16; ++l) qh[l + 16] |= static_cast<uint8_t>(qvals[idx++] << sh);
        }
    }
}

// L2-refined Q3_K block quantizer (256 floats -> 110 bytes, exact inverse of glimmer_host_dequant.hpp case 11)
static void quantize_block_q3_k(const float* x, uint8_t* dst) {
    std::memset(dst, 0, 110);
    float sub_d[16];
    float max_abs_d = 0.0f;

    for (int j = 0; j < 16; ++j) {
        const float* xj = x + j * 16;
        float amax = 0.0f;
        int imax = 0;
        for (int i = 0; i < 16; ++i) {
            float a = std::fabs(xj[i]);
            if (a > amax) { amax = a; imax = i; }
        }
        if (amax < 1e-12f) {
            sub_d[j] = 0.0f;
            continue;
        }
        // Choose sign so largest magnitude hits -4 (gives 4 levels instead of 3 on the larger tail!)
        float d = (xj[imax] < 0.0f) ? (amax / 4.0f) : (-amax / 4.0f);
        for (int it = 0; it < 3; ++it) {
            float inv_d = 1.0f / d;
            float sxq = 0.0f, sq2 = 0.0f;
            for (int i = 0; i < 16; ++i) {
                int q = std::clamp(static_cast<int>(std::lrintf(xj[i] * inv_d)), -4, 3);
                float fq = static_cast<float>(q);
                sxq += xj[i] * fq;
                sq2 += fq * fq;
            }
            if (sq2 > 1e-6f && std::fabs(sxq) > 1e-12f) d = sxq / sq2;
        }
        sub_d[j] = d;
        float ad = std::fabs(d);
        if (ad > max_abs_d) max_abs_d = ad;
    }

    const uint16_t d_bits = f32_to_fp16_bits(max_abs_d / 31.0f);
    const float d_all = fp16_bits_to_f32(d_bits);
    wr_u16_le(dst + 108, d_bits);

    uint8_t u6[16];
    int8_t qvals[256];
    for (int j = 0; j < 16; ++j) {
        int isc = (d_all > 0.0f) ? std::clamp(static_cast<int>(std::lrintf(sub_d[j] / d_all)), -32, 31) : 0;
        u6[j] = static_cast<uint8_t>(isc + 32); // 0..63
        const float dl = d_all * static_cast<float>(isc);
        const float inv_dl = (std::fabs(dl) > 1e-12f) ? (1.0f / dl) : 0.0f;
        const float* xj = x + j * 16;
        for (int i = 0; i < 16; ++i) {
            int q = (std::fabs(dl) > 1e-12f) ? std::clamp(static_cast<int>(std::lrintf(xj[i] * inv_dl)), -4, 3) : 0;
            qvals[j * 16 + i] = static_cast<int8_t>(q);
        }
    }

    // Pack 16 6-bit scales u6[0..15] into 12 bytes at dst + 96 (exact inverse of glimmer_host_dequant.hpp:233-239)
    uint32_t w0 = 0, w1 = 0, w2 = 0;
    for (int i = 0; i < 4; ++i) {
        w0 |= (static_cast<uint32_t>(u6[i] & 0x0Fu) | (static_cast<uint32_t>(u6[8 + i] & 0x0Fu) << 4)) << (8 * i);
        w1 |= (static_cast<uint32_t>(u6[4 + i] & 0x0Fu) | (static_cast<uint32_t>(u6[12 + i] & 0x0Fu) << 4)) << (8 * i);
        uint32_t hi_byte = ((u6[i] >> 4) & 3u)
                         | (((u6[4 + i] >> 4) & 3u) << 2)
                         | (((u6[8 + i] >> 4) & 3u) << 4)
                         | (((u6[12 + i] >> 4) & 3u) << 6);
        w2 |= (hi_byte << (8 * i));
    }
    uint32_t sc_pack[3] = {w0, w1, w2};
    std::memcpy(dst + 96, sc_pack, 12);

    // Pack hmask[32] and qs[64]
    uint8_t* hm = dst;
    uint8_t* qs = dst + 32;
    int idx = 0;
    uint8_t bit = 1u;
    for (int half = 0; half < 2; ++half) {
        uint8_t* qh = qs + half * 32;
        for (int sh = 0; sh < 8; sh += 2) {
            for (int l = 0; l < 16; ++l) {
                int q = qvals[idx++];
                if (q >= 0) { hm[l] |= bit; qh[l] |= static_cast<uint8_t>((q & 3) << sh); }
                else        {               qh[l] |= static_cast<uint8_t>(((q + 4) & 3) << sh); }
            }
            for (int l = 0; l < 16; ++l) {
                int q = qvals[idx++];
                if (q >= 0) { hm[l + 16] |= bit; qh[l + 16] |= static_cast<uint8_t>((q & 3) << sh); }
                else        {                    qh[l + 16] |= static_cast<uint8_t>(((q + 4) & 3) << sh); }
            }
            bit = static_cast<uint8_t>(bit << 1);
        }
    }
}

struct TensorMeta {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t src_qtype = 0;
    uint64_t src_off = 0;
    uint32_t dst_qtype = 0;
    uint64_t dst_off = 0;
    uint64_t src_bytes = 0;
    uint64_t dst_bytes = 0;
    uint64_t n_elems = 0;
};

static uint64_t qtype_bytes(uint32_t qt, uint64_t n) {
    switch (qt) {
        case 0: return n * 4;
        case 1: return n * 2;
        case 8: return (n / 32) * 34;
        case 10: return (n / 256) * 84;
        case 11: return (n / 256) * 110;
        case 12: return (n / 256) * 144;
        case 13: return (n / 256) * 176;
        case 14: return (n / 256) * 210;
        case 30: return n * 2;
        default: throw std::runtime_error("Unsupported qtype: " + std::to_string(qt));
    }
}

static void skip_gguf_val(std::ifstream& f, uint32_t vt) {
    auto r_u64 = [&]() { uint64_t v = 0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
    auto r_u32 = [&]() { uint32_t v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
    switch (vt) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
        case 2: case 3: f.seekg(2, std::ios::cur); break;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
        case 8: { uint64_t n = r_u64(); f.seekg(static_cast<std::streamoff>(n), std::ios::cur); break; }
        case 9: {
            uint32_t at = r_u32();
            uint64_t al = r_u64();
            for (uint64_t i = 0; i < al; ++i) skip_gguf_val(f, at);
            break;
        }
        default: throw std::runtime_error("Unknown GGUF val type: " + std::to_string(vt));
    }
}

static uint32_t pick_dst_qtype(const std::string& mode, const std::string& name, uint32_t src_qt, uint64_t n_elems) {
    // Never touch 1D vectors/norms/F32 or host selectors (already in RAM, 0 VRAM!)
    if (src_qt == 0 || src_qt == 1 || src_qt == 30) return src_qt;
    if (name.find("selector_") != std::string::npos) return src_qt;
    if ((n_elems % 256) != 0) return src_qt;

    const bool is_ffn = (name.find("ffn_gate") != std::string::npos ||
                         name.find("ffn_up") != std::string::npos ||
                         name.find("ffn_down") != std::string::npos);
    if (mode == "q3k_all") return 11;
    if (mode == "q2k_hybrid") return is_ffn ? 10 : 11;
    if (mode == "q2k_all") return 10;
    throw std::runtime_error("Unknown mode: " + mode);
}

static void self_test() {
    float orig[256], recon[256];
    for (int i = 0; i < 256; ++i) {
        orig[i] = std::sin(i * 0.37f) * 0.08f + ((i % 17 == 0) ? 0.15f : -0.02f);
    }
    uint8_t b2[84], b3[110];
    quantize_block_q2_k(orig, b2);
    quantize_block_q3_k(orig, b3);
    if (!dequant_row(10, b2, recon, 256)) throw std::runtime_error("Q2_K self-test decode failed");
    double mse2 = 0.0, var = 0.0;
    for (int i = 0; i < 256; ++i) { mse2 += (orig[i] - recon[i]) * (orig[i] - recon[i]); var += orig[i] * orig[i]; }
    if (!dequant_row(11, b3, recon, 256)) throw std::runtime_error("Q3_K self-test decode failed");
    double mse3 = 0.0;
    for (int i = 0; i < 256; ++i) { mse3 += (orig[i] - recon[i]) * (orig[i] - recon[i]); }
    std::printf("[self_test] Q2_K rel_rmse=%.4f | Q3_K rel_rmse=%.4f\n", std::sqrt(mse2 / var), std::sqrt(mse3 / var));
    if (std::sqrt(mse2 / var) > 0.35 || std::sqrt(mse3 / var) > 0.20) {
        throw std::runtime_error("Self-test RMSE too high!");
    }
}

int main(int argc, char** argv) {
    try {
        self_test();
        if (argc < 4) {
            std::cerr << "Usage: quant_dflash <src.gguf> <dst.gguf> <q3k_all|q2k_hybrid|q2k_all>\n";
            return 2;
        }
        const std::string src_path = argv[1];
        const std::string dst_path = argv[2];
        const std::string mode = argv[3];
        {
            std::error_code ec;
            if (std::filesystem::exists(dst_path, ec) &&
                std::filesystem::equivalent(src_path, dst_path, ec)) {
                throw std::runtime_error("Source and destination paths must not refer to the same file");
            }
        }

        auto read_exact = [](std::ifstream& s, void* p, std::streamsize n, const char* what) {
            if (!s.read(reinterpret_cast<char*>(p), n) || s.gcount() != n) {
                throw std::runtime_error(std::string("Truncated/failed read while reading ") + what);
            }
        };
        auto write_exact = [](std::ofstream& s, const void* p, std::streamsize n, const char* what) {
            if (!s.write(reinterpret_cast<const char*>(p), n)) {
                throw std::runtime_error(std::string("Failed write while writing ") + what);
            }
        };

        std::ifstream fin(src_path, std::ios::binary);
        if (!fin) throw std::runtime_error("Cannot open " + src_path);

        char magic[4];
        read_exact(fin, magic, 4, "GGUF magic");
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file");
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        read_exact(fin, &ver, 4, "GGUF version");
        read_exact(fin, &n_tensors, 8, "tensor count");
        read_exact(fin, &n_kv, 8, "kv count");

        for (uint64_t i = 0; i < n_kv; ++i) {
            uint64_t klen = 0;
            read_exact(fin, &klen, 8, "kv key len");
            fin.seekg(static_cast<std::streamoff>(klen), std::ios::cur);
            uint32_t vt = 0;
            read_exact(fin, &vt, 4, "kv val type");
            skip_gguf_val(fin, vt);
            if (!fin) throw std::runtime_error("Failed while skipping GGUF KV metadata");
        }
        const uint64_t kv_end_pos = static_cast<uint64_t>(fin.tellg());

        // Copy raw header + KV metadata verbatim
        std::vector<uint8_t> header_kv(kv_end_pos);
        fin.seekg(0, std::ios::beg);
        read_exact(fin, header_kv.data(), static_cast<std::streamsize>(kv_end_pos), "header+kv");

        std::vector<TensorMeta> metas(n_tensors);
        uint64_t cur_dst_off = 0;
        auto align32 = [](uint64_t x) { return (x + 31ull) & ~31ull; };

        for (uint64_t i = 0; i < n_tensors; ++i) {
            auto& m = metas[i];
            uint64_t nlen = 0;
            read_exact(fin, &nlen, 8, "tensor name len");
            m.name.resize(nlen);
            read_exact(fin, m.name.data(), static_cast<std::streamsize>(nlen), "tensor name");
            uint32_t nd = 0;
            read_exact(fin, &nd, 4, "tensor ndims");
            m.dims.resize(nd);
            m.n_elems = 1;
            for (uint32_t d = 0; d < nd; ++d) {
                read_exact(fin, &m.dims[d], 8, "tensor dim");
                m.n_elems *= m.dims[d];
            }
            read_exact(fin, &m.src_qtype, 4, "tensor qtype");
            read_exact(fin, &m.src_off, 8, "tensor offset");
            m.src_bytes = qtype_bytes(m.src_qtype, m.n_elems);
            m.dst_qtype = pick_dst_qtype(mode, m.name, m.src_qtype, m.n_elems);
            m.dst_bytes = qtype_bytes(m.dst_qtype, m.n_elems);
            m.dst_off = cur_dst_off;
            cur_dst_off = align32(cur_dst_off + m.dst_bytes);
        }
        const uint64_t src_data_base = align32(static_cast<uint64_t>(fin.tellg()));

        std::ofstream fout(dst_path, std::ios::binary | std::ios::trunc);
        if (!fout) throw std::runtime_error("Cannot open " + dst_path);
        write_exact(fout, header_kv.data(), static_cast<std::streamsize>(header_kv.size()), "header+kv");
        for (const auto& m : metas) {
            uint64_t nlen = m.name.size();
            write_exact(fout, &nlen, 8, "tensor name len");
            write_exact(fout, m.name.data(), static_cast<std::streamsize>(nlen), "tensor name");
            uint32_t nd = static_cast<uint32_t>(m.dims.size());
            write_exact(fout, &nd, 4, "tensor ndims");
            for (uint64_t d : m.dims) write_exact(fout, &d, 8, "tensor dim");
            write_exact(fout, &m.dst_qtype, 4, "tensor qtype");
            write_exact(fout, &m.dst_off, 8, "tensor offset");
        }
        const uint64_t dst_hdr_end = static_cast<uint64_t>(fout.tellp());
        const uint64_t dst_data_base = align32(dst_hdr_end);
        const std::vector<uint8_t> zeros(32, 0);
        if (dst_data_base > dst_hdr_end) {
            write_exact(fout, zeros.data(), static_cast<std::streamsize>(dst_data_base - dst_hdr_end), "header pad");
        }

        uint64_t total_src = 0, total_dst = 0;
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (const auto& m : metas) {
            total_src += m.src_bytes;
            total_dst += m.dst_bytes;
            std::vector<uint8_t> src_buf(m.src_bytes);
            fin.seekg(static_cast<std::streamoff>(src_data_base + m.src_off), std::ios::beg);
            read_exact(fin, src_buf.data(), static_cast<std::streamsize>(m.src_bytes), m.name.c_str());

            if (m.dst_qtype == m.src_qtype) {
                write_exact(fout, src_buf.data(), static_cast<std::streamsize>(src_buf.size()), m.name.c_str());
            } else {
                const int64_t n_blk = static_cast<int64_t>(m.n_elems / 256);
                const size_t src_blk_b = static_cast<size_t>(m.src_bytes / static_cast<uint64_t>(n_blk));
                const size_t dst_blk_b = (m.dst_qtype == 10) ? 84u : 110u;
                std::vector<uint8_t> dst_buf(m.dst_bytes);
                double t_err = 0.0, t_ref = 0.0;
                std::atomic<int> bad_nonfinite{0};
                #pragma omp parallel for schedule(static) reduction(+:t_err,t_ref)
                for (int64_t b = 0; b < n_blk; ++b) {
                    float ftmp[256], recon[256];
                    if (!dequant_row(static_cast<int>(m.src_qtype), src_buf.data() + static_cast<size_t>(b) * src_blk_b, ftmp, 256)) {
                        bad_nonfinite.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    bool ok_finite = true;
                    for (int k = 0; k < 256; ++k) {
                        if (!std::isfinite(ftmp[k])) { ok_finite = false; break; }
                    }
                    if (!ok_finite) {
                        bad_nonfinite.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    uint8_t* out_p = dst_buf.data() + static_cast<size_t>(b) * dst_blk_b;
                    if (m.dst_qtype == 10) quantize_block_q2_k(ftmp, out_p);
                    else                   quantize_block_q3_k(ftmp, out_p);
                    if ((b & 63) == 0) { // sample 1/64 blocks for fast RMSE report
                        dequant_row(static_cast<int>(m.dst_qtype), out_p, recon, 256);
                        for (int k = 0; k < 256; ++k) {
                            double d = ftmp[k] - recon[k];
                            t_err += d * d;
                            t_ref += static_cast<double>(ftmp[k]) * ftmp[k];
                        }
                    }
                }
                if (bad_nonfinite.load() > 0) {
                    throw std::runtime_error("Non-finite or undecodable source weights in tensor " + m.name);
                }
                sum_sq_err += t_err;
                sum_sq_ref += t_ref;
                write_exact(fout, dst_buf.data(), static_cast<std::streamsize>(dst_buf.size()), m.name.c_str());
            }
            const uint64_t pad = align32(m.dst_bytes) - m.dst_bytes;
            if (pad > 0) write_exact(fout, zeros.data(), static_cast<std::streamsize>(pad), "tensor pad");
        }
        fout.flush();
        if (!fout) throw std::runtime_error("Failed to flush destination GGUF " + dst_path);
        std::printf("[done:%s] %.1f MiB -> %.1f MiB (saved %.1f MiB) | sampled rel_rmse=%.4f | out=%s\n",
                    mode.c_str(),
                    total_src / 1048576.0, total_dst / 1048576.0, (total_src - total_dst) / 1048576.0,
                    std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12)), dst_path.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
