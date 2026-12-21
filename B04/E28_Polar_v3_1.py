#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E28 v3.1: E28 v3 + so sánh với D-SCFlip gốc (Chandesris, Savin, Declercq 2018)
và baseline "DSCF" của code E28 v1.

Bổ sung ở v3.1 (không đổi bất kỳ kết quả nào của các phương pháp v3):
- DSCFv1: baseline của E28 v1 (pool 32 vị trí |LLR| nhỏ nhất, alpha = 0.5 cố định, T = 10).
- DSCF{omega}_T{T}: D-SCFlip động, lật tối đa omega bit, danh sách L_flip cập nhật sau
  mỗi lần thử bằng LLR của chính lần thử đó (mặc định 2:10, 2:50, 3:400; 2:50 và 3:400
  là cấu hình của paper). alpha dùng chung giá trị hiệu chỉnh trên calibration.
  omega = 1 trùng hoàn toàn MetricFull (self-test kiểm tra).
- Họ kiểm định D-SCFlip riêng (Holm trong họ), không làm đổi họ chính của v3.

E28 v3: đối chứng công bằng, độc lập và kiểm định ghép cặp.

Thay đổi so với v2:
- Ablation chính của bộ lọc nhị phân: E28 vs SignTuned (mỗi bên tự hiệu chỉnh);
  SignMatched (dùng tham số của E28) chỉ còn là đối chứng phụ.
- Khi calibration tắt promotion (sentinel), decoder bỏ hẳn bước lưu LLR frozen
  và verify; các phép kiểm chính liên quan E28 ở SNR đó bị đánh dấu không áp dụng.
- Sinh thêm frame theo khối cho đến khi đạt số frame CRC-fail tối thiểu
  (mặc định 1000 cho calibration, 1000 cho test mỗi SNR); khối đầu giữ đúng seed v2.
- fail_ref không còn phụ thuộc thứ tự phương pháp.
- Thời gian CPU chỉ ghi vào CSV để chẩn đoán, không in và không dùng để kết luận.

Bộ giải mã là SC-Flip M_alpha bậc một, KHÔNG phải D-SCFlip động nhiều bit.
Giữ encoder/CRC/SC Min-Sum và quy tắc E28 của code B4-T02.
Mặc định: 3 Eb/N0 (1.5, 2, 2.5 dB), tối thiểu 6000 frame calibration + 2x6000 test,
tự tăng đến khi đủ số frame CRC-fail tối thiểu.
Dùng seed riêng mỗi SNR và mỗi tập. Alpha tối ưu Top-1 trên calibration,
chung cho full-rank baseline, E28 và hai đối chứng tỷ lệ âm.
Không có nhãn thật trong decoder. T10 chỉ là ngân sách / diagnostic.
Chạy Colab trực tiếp bằng cách dán toàn bộ code. CLI: python E28_Polar_v3.py
Thử nhanh CLI: python E28_Polar_v3_1.py --frames 300 --cal-frames 300 --cal-min-fail 0 --test-min-fail 0 --dscf 2:10
Yêu cầu numpy, scipy, matplotlib (tùy chọn đồ thị).
"""
import argparse
import csv
import json
import platform
from itertools import combinations
from scipy.stats import binomtest
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

# Cấu hình cố định của B4-T02; rate không tính CRC.
N = 1024
K_MSG = 512
CRC_LEN = 16
K_TOT = K_MSG + CRC_LEN
RATE = K_MSG / N
CRC_POLY = 0x8005
DESIGN_EBN0_DB = 2.5
ALPHA_V1 = 0.5  # alpha cố định của baseline DSCF trong code E28 v1
LEGACY_POOL = 32
NO_PROMOTION_MIN_BITS = N + 1  # sentinel: calibration chọn "không promote"


def promotion_enabled(min_bits):
    """True nếu cấu hình verify thật sự có thể promote (không phải sentinel tắt)."""
    return min_bits is not None and int(min_bits) <= N
TOP = 4
BUDGETS = (1, 2, 3)  # primary BLER outcomes
T = 10  # common retry budget; T4/T10 only diagnostics

# ------------------------------------------------------------------
# 1) Chọn vị trí bit đóng băng bằng Gaussian Approximation (GA)
# ------------------------------------------------------------------
def _phi(x):
    """Hàm phi(x) dùng trong GA (xấp xỉ chuẩn của Trifonov). x > 0."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = x < 10.0
    out[small] = np.exp(-0.4527 * x[small] ** 0.86 + 0.0218)
    xl = x[~small]
    out[~small] = np.sqrt(np.pi / xl) * np.exp(-xl / 4.0) * (1.0 - 10.0 / (7.0 * xl))
    return out


def _phi_inv(y):
    """Nghịch đảo của phi bằng tìm nhị phân (phi giảm dần theo x)."""
    y = np.asarray(y, dtype=np.float64)
    lo = np.full_like(y, 1e-9)
    hi = np.full_like(y, 1e4)
    for _ in range(80):
        mid = np.sqrt(lo * hi)            # tìm nhị phân trên thang log
        too_big = _phi(mid) < y           # phi(mid) nhỏ hơn y nghĩa là mid quá lớn
        hi = np.where(too_big, mid, hi)
        lo = np.where(too_big, lo, mid)
    return np.sqrt(lo * hi)


def channel_reliability(n=N, design_ebn0_db=DESIGN_EBN0_DB, legacy=False):
    """
    Trả về mảng độ tin cậy của N kênh con (số càng lớn càng tin cậy).
    Dùng Gaussian Approximation: theo dõi trung bình LLR của từng kênh con.
    """
    ebn0 = 10.0 ** (design_ebn0_db / 10.0)
    m = np.full(n, 4.0 * RATE * ebn0)          # trung bình LLR của kênh gốc
    idx = np.arange(n)
    levels = int(np.log2(n))
    for lev in range(levels - 1, -1, -1):          # duyệt bit của chỉ số từ MSB đến LSB
        bit = (idx >> lev) & 1
        p = _phi(m)
        # Tránh cancellation khi p rất nhỏ; legacy chỉ dùng để kiểm thử GA.
        y = 1.0 - (1.0 - p)**2 if legacy else 2.0*p - p*p
        worse = _phi_inv(y)
        better = 2.0 * m                                 # kênh "tốt hơn" (bit = 1, hàm g)
        m = np.where(bit == 1, better, worse)
    return m


def build_info_set(n=N, k=K_TOT, design_ebn0_db=DESIGN_EBN0_DB):
    """Trả về (info_idx, frozen_mask). info_idx: các vị trí chứa bit thông tin, đã sắp tăng dần."""
    rel = channel_reliability(n, design_ebn0_db)
    info_idx = np.sort(np.argsort(-rel, kind="stable")[:k])   # chọn k kênh tin cậy nhất
    frozen_mask = np.ones(n, dtype=bool)
    frozen_mask[info_idx] = False
    return info_idx, frozen_mask


# ------------------------------------------------------------------
# 2) CRC (kiểm tra lỗi)
# ------------------------------------------------------------------
def _crc_remainder_serial(bits, poly=CRC_POLY, crc_len=CRC_LEN):
    """CRC tính tuần tự từng bit (chậm, chỉ dùng để dựng ma trận CRC một lần)."""
    reg = [0] * crc_len
    for b in bits:
        feedback = reg[0] ^ int(b)
        reg = reg[1:] + [0]
        if feedback:
            for j in range(crc_len):
                reg[j] ^= (poly >> (crc_len - 1 - j)) & 1
    return reg


def build_crc_matrices(k_msg=K_MSG, crc_len=CRC_LEN):
    """
    CRC là phép tuyến tính trên GF(2) nên có thể viết thành phép nhân ma trận:
        crc      = (message @ M_enc) mod 2          -> CRC cần thêm vào cuối bản tin
        syndrome = (u_info @ M_chk) mod 2           -> bằng 0 nghĩa là CRC đúng
    Hàng i của M_enc là CRC của bản tin chỉ có đúng bit thứ i bằng 1.
    """
    m_enc = np.zeros((k_msg, crc_len), dtype=np.uint8)
    for i in range(k_msg):
        unit = [0] * k_msg
        unit[i] = 1
        m_enc[i] = _crc_remainder_serial(unit)
    # Kiểm tra: CRC tính lại từ message phải trùng 16 bit CRC nhận được -> XOR hai vế bằng 0
    m_chk = np.vstack([m_enc, np.eye(crc_len, dtype=np.uint8)])
    return m_enc, m_chk


_CRC_ENC, _CRC_CHK = None, None


def _get_crc():
    global _CRC_ENC, _CRC_CHK
    if _CRC_ENC is None:
        _CRC_ENC, _CRC_CHK = build_crc_matrices()
    return _CRC_ENC, _CRC_CHK


def crc_attach(msg):
    """Thêm CRC vào cuối message. msg: (B, K_MSG) -> (B, K_TOT)."""
    m_enc, _ = _get_crc()
    crc = (msg.astype(np.int32) @ m_enc.astype(np.int32)) % 2
    return np.concatenate([msg, crc.astype(msg.dtype)], axis=1)


def crc_ok(u_info):
    """Kiểm tra CRC. u_info: (B, K_TOT) -> mảng bool (B,), True nếu CRC đúng."""
    _, m_chk = _get_crc()
    syndrome = (u_info.astype(np.int32) @ m_chk.astype(np.int32)) % 2
    return ~syndrome.any(axis=1)


# ------------------------------------------------------------------
# 3) Bộ mã hóa Polar và kênh BPSK + AWGN
# ------------------------------------------------------------------
def polar_encode(u):
    """
    Mã hóa Polar. u: (B, N) gồm bit thông tin và bit đóng băng (=0).
    Mỗi tầng 'butterfly': nửa đầu XOR nửa sau (khớp với bộ giải mã SC bên dưới).
    """
    x = u.copy().astype(np.uint8)
    b, n = x.shape
    h = 1
    while h < n:
        y = x.reshape(b, -1, 2, h)      # chia thành các khối [nửa đầu | nửa sau]
        y[:, :, 0, :] ^= y[:, :, 1, :]
        h *= 2
    return x


def transmit(x, sigma, rng):
    """BPSK (bit 0 -> +1, bit 1 -> -1) rồi cộng nhiễu Gauss. Trả về LLR kênh = 2y / sigma^2."""
    s = 1.0 - 2.0 * x.astype(np.float32)
    y = s + sigma * rng.standard_normal(s.shape).astype(np.float32)
    return (2.0 * y / (sigma ** 2)).astype(np.float32)

# ------------------------------------------------------------------
# 4) SC Min-Sum, lưu LLR quyết định của frozen bit nếu cần
# ------------------------------------------------------------------
def sc_decode(llr, frozen_mask, flip_pos=None, record_frozen=False, flip_mask=None):
    """Có thể lật đúng một information bit ở từng frame, không lật frozen."""
    b, n = llr.shape
    u_hat = np.zeros((b, n), dtype=np.uint8)
    dec_llr = np.zeros((b, n), dtype=np.float32)

    def recurse(l, lo):
        m = l.shape[1]
        if m == 1:
            if frozen_mask[lo]:
                if record_frozen:
                    dec_llr[:, lo] = l[:, 0]
                bit = np.zeros(b, dtype=np.uint8)
            else:
                bit = (l[:, 0] < 0).astype(np.uint8)
                dec_llr[:, lo] = l[:, 0]
                if flip_pos is not None:
                    bit ^= (flip_pos == lo).astype(np.uint8)
                if flip_mask is not None:  # D-SCFlip: lật nhiều vị trí cùng lúc
                    bit ^= flip_mask[:, lo].astype(np.uint8)
            u_hat[:, lo] = bit
            return bit[:, None]
        h = m // 2
        a, c = l[:, :h], l[:, h:]
        # f: nhánh trái; g: nhánh phải, phụ thuộc partial sum của nhánh trái.
        left = recurse(np.sign(a) * np.sign(c) * np.minimum(np.abs(a), np.abs(c)), lo)
        right = recurse(c + (1.0 - 2.0 * left.astype(np.float32)) * a, lo + h)
        return np.concatenate([left ^ right, right], axis=1)

    recurse(llr.astype(np.float32), 0)
    recurse = None
    return u_hat, dec_llr


def dataset(frame_count, seed, snr_db, info):
    """Sinh toàn bộ dữ liệu một lần theo đúng thứ tự RNG E28; dùng chung giữa các phương pháp."""
    rng = np.random.default_rng(seed)
    u = np.zeros((frame_count, N), dtype=np.uint8)
    u[:, info] = crc_attach(rng.integers(0, 2, (frame_count, K_MSG), dtype=np.uint8))
    sigma = np.sqrt(1.0 / (2.0 * RATE * 10.0 ** (snr_db / 10.0)))
    return transmit(polar_encode(u), sigma, rng), u[:, info]



def dataset_min_fail(seed, snr_db, info, frozen, min_frames, min_fail, max_frames, chunk=6000):
    """Khối đầu giống hệt dataset(min_frames, seed) của v2. Nếu số frame CRC-fail
    chưa đạt min_fail, sinh thêm từng khối với SeedSequence([seed, c]) (luồng ngẫu
    nhiên độc lập, không trùng các seed nguyên) cho tới khi đủ hoặc chạm max_frames.
    Chỉ dùng CRC (thông tin decoder có) để đếm, không dùng nhãn."""
    xs, us, fails, chunks = [], [], 0, 0
    x, u = dataset(min_frames, seed, snr_db, info)
    while True:
        h, _ = sc_decode(x, frozen)
        fails += int((~crc_ok(h[:, info])).sum())
        xs.append(x); us.append(u)
        total = sum(len(a) for a in xs)
        if fails >= min_fail or total >= max_frames:
            break
        chunks += 1
        x, u = dataset(min(chunk, max_frames - total), np.random.SeedSequence([int(seed), chunks]), snr_db, info)
    return np.concatenate(xs), np.concatenate(us), dict(frames=sum(len(a) for a in xs),
                                                        crc_fail=fails, extra_chunks=chunks)


def rank_metric(dec_info, alpha, pool=None):
    """M_alpha bậc 1 (j<=i), xếp toàn bộ K_TOT theo metric; pool=32 chỉ là ablation."""
    if dec_info.ndim != 2 or dec_info.shape[1] != K_TOT:
        raise ValueError("rank_metric nhận đúng LLR của K_TOT vị trí thông tin")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha phải dương và hữu hạn")
    x = np.abs(dec_info).astype(np.float64)
    m = x + np.cumsum(np.log1p(np.exp(-alpha*x))/alpha, axis=1)
    if pool is None:
        return np.argsort(m, axis=1, kind="stable")
    if not isinstance(pool, int) or not TOP <= pool <= K_TOT:
        raise ValueError("pool không hợp lệ")
    cand = np.argsort(x, axis=1, kind="stable")[:, :pool]
    return np.take_along_axis(cand, np.argsort(np.take_along_axis(m, cand, axis=1),
                                              axis=1, kind="stable"), axis=1)


class FrozenVerifier:
    def __init__(self, info, frozen):
        self.info = info
        self.frozen_positions = np.flatnonzero(frozen)
        f = self.frozen_positions
        self.split = np.searchsorted(f, info)
        # LUT: j > A và popcount(j & ~A)=1. Đúng một bit 0->1;
        # các bit 1->0 khác ĐƯỢC PHÉP. Không phải j = A | 2**k.
        popcount = np.array([bin(i).count("1") for i in range(N)])
        lists = [np.flatnonzero((f > a) & (popcount[f & ~int(a)] == 1))
                 for a in info]
        self.lut = np.full((len(info), max(map(len, lists))), -1, dtype=np.int16)
        for i, arr in enumerate(lists):
            self.lut[i, :len(arr)] = arr
        # COUNT[A,B] là số bit đã chọn nằm trước B. LUT lưu theo thứ tự tăng.
        self.count = np.array([np.searchsorted(arr, self.split) for arr in lists],
                              dtype=np.int16)

    def promote(self, dec, base, threshold, min_bits, binary=True, collect=False):
        """Chỉ xét top-4 candidate và chỉ đưa một người thắng lên đầu.

        A là đối thủ xuất hiện sớm hơn B theo thứ tự SC.
        Cửa sổ A < j < B; không sử dụng thông tin sau B.
        Nếu N_F >= min_bits và N_V/N_F >= threshold: B <- A.
        Không loại bỏ bất kỳ candidate nào. Không có thông tin bit gốc/First Error.
        """
        if not isinstance(min_bits, (int, np.integer)) or min_bits < 1:
            raise ValueError("min_bits phải là số nguyên >= 1")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold phải nằm trong [0,1]")
        stats = dict(comparisons=0, all_interval_bits=0, selected_bits=0,
                     eligible_bits=0, promotions=0)
        if not len(base):
            return base.copy(), stats if collect else None
        winner = base[:, 0].copy()
        winner_rank = np.zeros(len(base), dtype=np.int32)
        neg = dec[:, self.frozen_positions] < 0
        # Nhánh không lọc dùng prefix sum; nhánh lọc tra LUT như E28 gốc.
        if not binary:
            prefix = np.pad(np.cumsum(neg, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
        ratio = Fraction(str(threshold))
        for rank in range(1, min(TOP, base.shape[1])):
            a = base[:, rank]
            r = np.flatnonzero(a < winner)
            if not len(r):
                continue
            n_all = self.split[winner[r]] - self.split[a[r]]
            n = self.count[a[r], winner[r]].astype(np.int32) if binary else n_all
            if collect:
                stats["comparisons"] += len(r)
                stats["all_interval_bits"] += int(n_all.sum())
                stats["selected_bits"] += int(n.sum())
            valid = n >= min_bits
            r, n = r[valid], n[valid]
            if not len(r):
                continue
            if collect:
                stats["eligible_bits"] += int(n.sum())
            if binary:
                starts = np.cumsum(n) - n
                rr = np.repeat(r, n)
                offset = np.arange(int(n.sum())) - np.repeat(starts, n)
                cols = self.lut[a[rr], offset]
                negative_count = np.add.reduceat(neg[rr, cols].astype(np.int32), starts)
            else:
                negative_count = prefix[r, self.split[winner[r]]] - prefix[r, self.split[a[r]]]
            # So sánh nguyên, không cần phép chia trong đường quyết định.
            # Ví dụ tau=.6 -> 5*N_V >= 3*N_F.
            accept = negative_count * ratio.denominator >= n * ratio.numerator
            s = r[accept]
            winner[s] = a[s]
            winner_rank[s] = rank
            if collect:
                stats["promotions"] += len(s)
        order = base.copy()
        for rank in range(1, min(TOP, base.shape[1])):
            r = np.flatnonzero(winner_rank == rank)
            order[r, 1:rank+1] = base[r, :rank]
            order[r, 0] = winner[r]
        return order, stats if collect else None


# ------------------------------------------------------------------
# 6) Kiểm thử độc lập đặc tả và bộ giải mã
# ------------------------------------------------------------------
def relation_spec(a, j):
    """Đặc tả dùng chữ số nhị phân, độc lập với implementation popcount/LUT."""
    aa, jj = format(int(a), "b").zfill(N.bit_length()-1), format(int(j), "b").zfill(N.bit_length()-1)
    return sum(x == "0" and y == "1" for x, y in zip(aa, jj)) == 1


def direct_reference(dec, base, v, th, m, binary):
    out = base.copy()
    ratio = Fraction(str(th))
    for i, row in enumerate(base):
        winner, rank = row[0], 0
        for k, a in enumerate(row[1:TOP], 1):
            if a >= winner:
                continue
            A, B = v.info[a], v.info[winner]
            fs = [int(j) for j in v.frozen_positions
                  if A < j < B and (not binary or relation_spec(A, j))]
            if len(fs) >= m:
                nv = int((dec[i, fs] < 0).sum())
                if nv * ratio.denominator >= len(fs) * ratio.numerator:
                    winner, rank = a, k
        out[i, :rank+1] = np.r_[winner, row[:rank]]
    return out


def self_test(info, frozen, v):
    rng = np.random.default_rng(42)
    # CRC-16/UMTS (poly 0x8005, init/refin/refout/xorout = 0)
    digits = np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8))
    crc = int("".join(map(str, _crc_remainder_serial(digits))), 2)
    assert crc == 0xFEE8
    u = np.zeros((4,N), dtype=np.uint8)
    u[:,info] = crc_attach(rng.integers(0,2,(4,K_MSG), dtype=np.uint8))
    assert crc_ok(u[:,info]).all()
    corrupted = u[:,info].copy()
    corrupted[0,0] ^= 1
    assert not crc_ok(corrupted)[0]
    ll = 40.0*(1.0 - 2.0*polar_encode(u).astype(np.float32))
    a,d = sc_decode(ll,frozen)
    b,e = sc_decode(ll,frozen,record_frozen=True)
    assert np.array_equal(a,u) and np.array_equal(a,b)
    assert np.array_equal(d[:,info],e[:,info])
    assert np.any(e[:,frozen] != 0)
    # 011 -> 100: đúng 1 chiều 0->1 và hai chiều 1->0, được chấp nhận.
    assert relation_spec(3,4) and relation_spec(3,7)
    # 000 -> 011: 2 chiều 0->1, reject.
    assert not relation_spec(0,3)
    # Đối chiếu độc lập một mẫu LUT, và strict superset không có frozen bit.
    strict_pairs = 0
    for A in info:
        for k in range(N.bit_length()-1):
            J = int(A) | (1<<k)
            if J != A and frozen[J]:
                strict_pairs += 1
    for idx in rng.choice(len(info), 32, replace=False):
        A = int(info[idx])
        expected = np.array([k for k,j in enumerate(v.frozen_positions)
                             if j > A and relation_spec(A,j)])
        actual = v.lut[idx][v.lut[idx]>=0]
        assert np.array_equal(expected,actual)
        for bidx in rng.choice(len(info), 8, replace=False):
            count = sum(v.frozen_positions[j]<info[bidx] for j in expected)
            assert count == v.count[idx,bidx]
    dec = rng.normal(size=(32,N)).astype(np.float32)
    full = rank_metric(dec[:,info], .5)
    assert full.shape == (32,K_TOT)
    assert np.array_equal(np.sort(full,axis=1),
                          np.broadcast_to(np.arange(K_TOT),full.shape))
    for binary in (False,True):
        for th,m in ((.6,4),(.5,1),(1.,8)):
            order,_ = v.promote(dec,full,th,m,binary)
            assert np.array_equal(order,direct_reference(dec,full,v,th,m,binary))
            assert np.array_equal(np.sort(order[:,:TOP],axis=1),np.sort(full[:,:TOP],axis=1))
            assert np.array_equal(order[:,TOP:],full[:,TOP:])
    for invalid in (0,-1):
        try:
            v.promote(dec,full,.5,invalid)
            raise AssertionError("min_bits không bị reject")
        except ValueError:
            pass
    try:
        rank_metric(dec,.5)
        raise AssertionError("rank_metric nhận sai shape")
    except ValueError:
        pass
    # Sentinel tắt promotion: Sign/E28 phải trùng hoàn toàn Metric (kể cả không lưu frozen).
    assert promotion_enabled(1) and promotion_enabled(N) and not promotion_enabled(NO_PROMOTION_MIN_BITS)
    xs,_ = dataset(300, 7, 1.5, info)
    rm = decode(xs, v, "Metric", .5)
    for mode in ("Sign","E28"):
        ro = decode(xs, v, mode, .5, 1., NO_PROMOTION_MIN_BITS)
        assert np.array_equal(ro["order"], rm["order"]) and np.array_equal(ro["final"], rm["final"])
    # Khối dữ liệu đầu tiên của dataset_min_fail trùng dataset() của v2.
    xa,ua = dataset(500, 11, 2.0, info)
    xb,ub,_ = dataset_min_fail(11, 2.0, info, frozen, 500, 0, 500)
    assert np.array_equal(xa,xb) and np.array_equal(ua,ub)
    # D-SCFlip: omega=1 trùng MetricFull; omega=2,3 trùng bản tham chiếu từng frame.
    xd,_ = dataset(400, 5, 1.5, info)
    r_full = decode(xd, v, "Metric", .5)
    r_d1 = decode_dscf(xd, v, .5, T, 1)
    for k in ("accepted_at","attempts","final"):
        assert np.array_equal(r_full[k], r_d1[k]), ("DSCF omega=1 khác MetricFull", k)
    for omega,budget in ((2,8),(3,12)):
        rd = decode_dscf(xd, v, .5, budget, omega, trace=True)
        for j,fi in enumerate(rd["fail"][:40]):
            acc_ref, tried = dscf_reference(xd[fi], v, .5, budget, omega)
            assert rd["trace"][j] == tried, ("DSCF khác tham chiếu", omega, j)
            assert rd["accepted_at"][fi] == acc_ref
        assert rd["success_order"].max() >= 2 or omega == 1
    legacy = channel_reliability(legacy=True)
    fixed = channel_reliability()
    old_info = np.sort(np.argsort(-legacy,kind="stable")[:K_TOT])
    ga = dict(max_abs_GA_change=float(np.max(np.abs(legacy-fixed))),
              old_vs_fixed_GA_above_legacy_10000=int(((legacy>=9999)&(fixed<9999)).sum()),
              info_set_unchanged=bool(np.array_equal(old_info,info)),
              strict_superset_frozen_pairs=int(strict_pairs))
    print("Self-test: CRC vector, SC, LUT theo đặc tả chuỗi, full-rank, top4 invariant, guards, sentinel bypass, dataset chunk, D-SCFlip (omega=1 = MetricFull; omega=2,3 = tham chiếu): OK", flush=True)
    print("GA / strict superset:",ga,flush=True)
    return ga


# ------------------------------------------------------------------
# 7) Decoder — không nhận nhãn ground truth
# ------------------------------------------------------------------
def decode(llr, v, mode, alpha, threshold=None, min_bits=None, pool=None):
    """Khi min_bits là sentinel (promotion tắt), Sign/E28 chạy đúng như Metric:
    không lưu LLR frozen, không verify."""
    start = time.perf_counter()
    info = v.info
    frozen = np.ones(N,dtype=bool)
    frozen[info] = False
    verify = mode in ("Sign","E28") and promotion_enabled(min_bits)
    h,dec = sc_decode(llr,frozen,record_frozen=verify)
    initial = h[:,info].copy()
    estimated = initial.copy()
    success = crc_ok(initial)
    fail = np.flatnonzero(~success)
    accepted_at = np.where(success,0,-1)
    att = np.zeros(len(llr),dtype=np.int32)
    t_sc = time.perf_counter()
    base = rank_metric(dec[fail][:,info],alpha,pool)
    t_rank = time.perf_counter()
    if verify:
        order,_ = v.promote(dec[fail],base,threshold,min_bits,binary=(mode=="E28"))
    else:
        order = base
    t_verify = time.perf_counter()
    active = np.arange(len(fail))
    for k in range(min(T,order.shape[1])):
        if not len(active):
            break
        ix = fail[active]
        u2,_ = sc_decode(llr[ix],frozen,flip_pos=info[order[active,k]])
        ui2 = u2[:,info]
        good = crc_ok(ui2)
        att[ix] += 1
        estimated[ix[good]] = ui2[good]
        success[ix[good]] = True
        accepted_at[ix[good]] = k+1
        active = active[~good]
    end = time.perf_counter()
    return dict(initial=initial, fail=fail, base=base, order=order, final=estimated,
                attempts=att, success=success, accepted_at=accepted_at,
                time_sc_ms=(t_sc-start)*1000,time_rank_ms=(t_rank-t_sc)*1000,
                time_verify_ms=(t_verify-t_rank)*1000,time_retry_ms=(end-t_verify)*1000,
                time_total_ms=(end-start)*1000)


def decode_dscf(llr, v, alpha, budget, omega, trace=False):
    """D-SCFlip-omega (Chandesris, Savin, Declercq, IEEE Trans. Commun. 2018).
    - Khởi tạo L_flip: `budget` tập lật bậc 1 có metric M_alpha tốt nhất (LLR lần SC đầu).
    - Lần thử t: lấy tập tốt nhất chưa thử E_t, giải SC(E_t) (lật mọi vị trí trong E_t).
    - CRC sai và |E_t| < omega: sinh con E_t ∪ {i}, i > max(E_t), i thuộc A; metric dùng
      LLR của chính lần SC(E_t): sum_{j in E}|L_j| + (1/alpha) sum_{j in A, j<=i} ln(1+e^{-alpha|L_j|}).
    - Danh sách chưa thử giữ (budget - t) tập tốt nhất, tương đương L_flip kích thước T.
    omega = 1 trùng SC-Flip M_alpha bậc một (MetricFull). Không nhận nhãn."""
    if omega < 1 or budget < 1:
        raise ValueError("omega và budget phải >= 1")
    start = time.perf_counter()
    info = v.info
    frozen = np.ones(N,dtype=bool); frozen[info] = False
    h,dec = sc_decode(llr,frozen)
    initial = h[:,info].copy(); estimated = initial.copy()
    success = crc_ok(initial); fail = np.flatnonzero(~success)
    accepted_at = np.where(success,0,-1); att = np.zeros(len(llr),dtype=np.int32)
    success_order = np.zeros(len(llr),dtype=np.int16)
    B = len(fail); K = K_TOT; R = min(budget,K)
    Ld = dec[fail][:,info]
    base = rank_metric(Ld,alpha)          # thứ tự bậc 1 đầy đủ: dùng đo Top-1/Top-10
    t_sc = time.perf_counter()
    a = np.abs(Ld).astype(np.float64)
    m1 = a + np.cumsum(np.log1p(np.exp(-alpha*a))/alpha, axis=1)
    sets = np.full((B,R,omega),-1,dtype=np.int32); sets[:,:,0] = base[:,:R]
    mets = np.take_along_axis(m1,base[:,:R],axis=1)
    kidx = np.arange(K)
    tr = [[] for _ in range(B)] if trace else None
    active = np.arange(B)
    for t in range(budget):
        if not len(active):
            break
        E = sets[active,0,:].copy()
        sets[active,:-1] = sets[active,1:]; sets[active,-1] = -1
        mets[active,:-1] = mets[active,1:]; mets[active,-1] = np.inf
        has = E[:,0] >= 0
        if not has.all():
            active, E = active[has], E[has]
            if not len(active):
                break
        valid = E >= 0
        if trace:
            for j,row in enumerate(active):
                tr[row].append(tuple(int(q) for q in E[j][valid[j]]))
        ix = fail[active]
        fm = np.zeros((len(active),N),dtype=bool)
        rr,cc = np.nonzero(valid)
        fm[rr,info[E[rr,cc]]] = True
        u2,d2 = sc_decode(llr[ix],frozen,flip_mask=fm)
        ui2 = u2[:,info]; good = crc_ok(ui2)
        att[ix] += 1
        estimated[ix[good]] = ui2[good]; success[ix[good]] = True; accepted_at[ix[good]] = t+1
        order_E = valid.sum(axis=1)
        success_order[ix[good]] = order_E[good]
        rem = budget-(t+1)
        upd = np.flatnonzero(~good & (order_E < omega)) if rem > 0 else np.empty(0,dtype=int)
        if len(upd):
            rows = active[upd]
            Lc = np.abs(d2[upd][:,info]).astype(np.float64)
            pc = np.cumsum(np.log1p(np.exp(-alpha*Lc))/alpha, axis=1)
            Eu = E[upd]; ou = order_E[upd]
            last = Eu.max(axis=1)
            S = np.where(Eu >= 0, np.take_along_axis(Lc,np.maximum(Eu,0),axis=1), 0.).sum(axis=1)
            cm = S[:,None] + Lc + pc
            cm[kidx[None,:] <= last[:,None]] = np.inf
            allm = np.concatenate([mets[rows],cm],axis=1)
            sel = np.argsort(allm,axis=1,kind="stable")[:,:R]
            newm = np.take_along_axis(allm,sel,axis=1)
            from_pend = sel < R
            ps = sets[rows]
            newsets = np.full((len(rows),R,omega),-1,dtype=np.int32)
            pr,pcol = np.nonzero(from_pend)
            newsets[pr,pcol] = ps[pr,sel[pr,pcol]]
            cr,ccol = np.nonzero(~from_pend)
            newsets[cr,ccol] = Eu[cr]
            newsets[cr,ccol,ou[cr]] = sel[cr,ccol]-R
            newm[:,rem:] = np.inf
            newsets[~np.isfinite(newm)] = -1
            mets[rows] = newm; sets[rows] = newsets
        active = active[~good]
    end = time.perf_counter()
    out = dict(initial=initial, fail=fail, base=base, order=base, final=estimated,
               attempts=att, success=success, accepted_at=accepted_at, success_order=success_order,
               time_sc_ms=(t_sc-start)*1000, time_rank_ms=0., time_verify_ms=0.,
               time_retry_ms=(end-t_sc)*1000, time_total_ms=(end-start)*1000)
    if trace:
        out["trace"] = tr
    return out


def dscf_reference(llr_row, v, alpha, budget, omega):
    """Bản tham chiếu từng frame, viết thẳng theo mô tả thuật toán (chỉ dùng kiểm thử)."""
    info = v.info
    frozen = np.ones(N,dtype=bool); frozen[info] = False
    h,d = sc_decode(llr_row[None,:],frozen)
    if crc_ok(h[:,info])[0]:
        return 0, []
    K = K_TOT; R = min(budget,K)
    L = np.abs(d[0,info]).astype(np.float64)
    m1 = L + np.cumsum(np.log1p(np.exp(-alpha*L))/alpha)
    pending = [(float(m1[i]),(int(i),)) for i in np.argsort(m1,kind="stable")[:R]]
    tried = []
    for t in range(budget):
        if not pending:
            break
        _,E = pending.pop(0)
        tried.append(E)
        fm = np.zeros((1,N),dtype=bool); fm[0,info[list(E)]] = True
        u2,d2 = sc_decode(llr_row[None,:],frozen,flip_mask=fm)
        if crc_ok(u2[:,info])[0]:
            return t+1, tried
        rem = budget-(t+1)
        if rem > 0 and len(E) < omega:
            Lc = np.abs(d2[0,info]).astype(np.float64)
            pc = np.cumsum(np.log1p(np.exp(-alpha*Lc))/alpha)
            S = float(np.sum([Lc[j] for j in E]+[0.]*(omega-len(E))))
            children = [(S+Lc[i]+pc[i], E+(i,)) for i in range(max(E)+1,K)]
            pending = sorted(pending+children,key=lambda z:z[0])[:rem]
    return -1, tried


def evaluate(res,truth):
    """FE/CRC collision và paired outcomes chỉ tính SAU giải mã."""
    errors = res["initial"] != truth
    fail = res["fail"]
    # CRC fail => bản tin khác ground truth hợp lệ. Dùng assertion thay cho mask thừa.
    assert errors[fail].any(axis=1).all()
    bad = errors.any(axis=1)
    fe = errors[fail].argmax(axis=1)
    hit = res["order"][:,0] == fe
    base_hit = res["base"][:,0] == fe
    correct = ~(res["final"] != truth).any(axis=1)
    accepted = res["accepted_at"]
    good = {k:(accepted>=0)&(accepted<=k)&correct for k in (*BUDGETS,4,10)}
    row = dict(n_frames=len(truth),initial_bad=int(bad.sum()),crc_fail=len(fail),
               initial_undetected=int((bad & (accepted==0)).sum()),
               top1=int(hit.sum()),top1_den=len(fail),
               top10=int((res["base"][:,:10]==fe[:,None]).any(axis=1).sum()),
               coverage=int((res["base"]==fe[:,None]).any(axis=1).sum()),
               recovery=int((hit&~base_hit).sum()),damage=int((~hit&base_hit).sum()),
               changed=int((res["order"][:,0]!=res["base"][:,0]).sum()),
               retries=int(res["attempts"].sum()),
               undetected=int((res["success"]&~correct).sum()))
    final_ok = (accepted>=0)&correct
    for k in (*BUDGETS,4,10):
        row[f"bler_errors_t{k}"]=int((~good[k]).sum())
    row["bler_errors_final"]=int((~final_ok).sum())
    row["max_attempts"]=int(res["attempts"].max()) if len(res["attempts"]) else 0
    # Số frame sửa được bằng tập lật bậc w (phương pháp lật 1 bit: toàn bộ là bậc 1).
    so=res["success_order"] if "success_order" in res else np.where(accepted>0,1,0)
    for w in (1,2,3):
        row[f"corrected_by_order{w}"]=int(((so==w)&final_ok&(accepted>0)).sum())
    return row, {"top1":hit, **{f"BLER_T{k}":good[k] for k in BUDGETS},
                 "good_T4":good[4], "good_T10":good[10], "BLER_T10":good[10],
                 "BLER_final":final_ok, "attempts":res["attempts"]}


# ------------------------------------------------------------------
# 8) Calibration — mọi tham số được khóa trước khi tạo test
# ------------------------------------------------------------------
ALPHAS = (.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.7,.8,1.)
THRESHOLDS = (.4,.5,.55,.6,.65,.7,.75,.8,.9,1.)
MIN_BITS = (1,2,3,4,6,8)


def calibrate(llr, truth, v, frozen):
    h,dec=sc_decode(llr,frozen,record_frozen=True)
    fail=np.flatnonzero(~crc_ok(h[:,v.info]))
    if not len(fail):
        raise ValueError("Calibration không có CRC-failed frame: tăng cal-frames hoặc giảm SNR")
    fe=(h[fail][:,v.info]!=truth[fail]).argmax(1)
    d=dec[fail]
    dl=d[:,v.info]
    rows=[]
    for alpha in ALPHAS:
        order=rank_metric(dl,alpha)
        hits=int((order[:,0]==fe).sum())
        rows.append(dict(stage="alpha",method="MetricFull",alpha=alpha,
                         threshold="",min_bits="",top1=hits,n=len(fail),
                         changes=0))
    # Cùng mục tiêu Top1, nếu hòa ưu tiên alpha gần .5 rồi alpha nhỏ hơn.
    best=max(rows,key=lambda r:(r["top1"],-abs(r["alpha"]-.5),-r["alpha"]))
    alpha=best["alpha"]
    base=rank_metric(dl,alpha)
    selected={}
    for name,binary in (("Sign",False),("E28",True)):
        rr=[]
        # Có phương án không promote, thể hiện bằng m=N+1. Không dùng test để chọn.
        for th,m in [(t,m) for m in MIN_BITS for t in THRESHOLDS]+[(1.,NO_PROMOTION_MIN_BITS)]:
            order,_=v.promote(d,base,th,m,binary)
            hit=int((order[:,0]==fe).sum())
            changes=int((order[:,0]!=base[:,0]).sum())
            rr.append(dict(stage="verification",method=name,alpha=alpha,
                           threshold=th,min_bits=m,top1=hit,n=len(fail),changes=changes))
        # Nếu hòa, ưu tiên ít thay đổi, rồi chứng cứ nhiều bit và ngưỡng cao hơn.
        selected[name]=max(rr,key=lambda r:(r["top1"],-r["changes"],r["min_bits"],r["threshold"]))
        rows.extend(rr)
    return rows,dict(alpha=alpha,base_top1=best["top1"],n=len(fail),
                     E28=selected["E28"],Sign=selected["Sign"])


# ------------------------------------------------------------------
# 9) Ghép cặp McNemar exact (hai phía) + Holm
# ------------------------------------------------------------------
def mcnemar(a,b):
    """a là phương pháp tham chiếu; b là phương pháp so sánh. True = thành công."""
    a=np.asarray(a,bool); b=np.asarray(b,bool)
    if a.shape!=b.shape:
        raise ValueError("paired arrays must have same shape")
    wins=int((~a & b).sum())
    losses=int((a & ~b).sum())
    n=wins+losses
    return dict(n_pairs=len(a),wins=wins,losses=losses,
                gain_pp=100.0*(wins-losses)/len(a) if len(a) else 0.,
                p_exact=float(binomtest(wins,n,.5).pvalue) if n else 1.)


def holm(rows, key="p_exact", out="p_holm"):
    order=sorted(range(len(rows)),key=lambda i:rows[i][key])
    last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,(len(rows)-rank)*rows[i][key]))
        rows[i][out]=last


def write_csv(p,rows):
    if rows:
        with p.open("w",encoding="utf-8-sig",newline="") as f:
            dw=csv.DictWriter(f,fieldnames=list(rows[0]))
            dw.writeheader(); dw.writerows(rows)


def measure_seed(llr,truth,seed,snr,methods,v,frozen,repeats):
    """Chung dataset, xoay thứ tự, đo median. Không tính label evaluation vào thời gian."""
    times={m["name"]:[] for m in methods}
    records={}; outcomes={}; detailed=[]
    fail_ref=None
    sc_decode(llr[:min(64,len(llr))],frozen,record_frozen=True)
    for rep in range(repeats):
        shift=rep%len(methods)
        for m in methods[shift:]+methods[:shift]:
            name=m["name"]
            if m["mode"]=="DSCF":
                res=decode_dscf(llr,v,m["alpha"],m["budget"],m["omega"])
            else:
                res=decode(llr,v,m["mode"],m["alpha"],m["threshold"],m["min_bits"],m["pool"])
            ts={k:res[k] for k in ("time_sc_ms","time_rank_ms","time_verify_ms","time_retry_ms","time_total_ms")}
            times[name].append(ts)
            detailed.append(dict(snr=snr,seed=seed,repeat=rep,method=name,**ts))
            counts,oc=evaluate(res,truth)
            if rep==0:
                records[name]=counts; outcomes[name]=oc
                if fail_ref is None:
                    fail_ref=res["fail"]
                assert np.array_equal(res["fail"],fail_ref)
            else:
                assert counts==records[name]
                assert all(np.array_equal(oc[k],outcomes[name][k]) for k in oc)
    # Thời gian verifier riêng và thuật toán đếm workload.
    h,d=sc_decode(llr,frozen,record_frozen=True)
    fail=np.flatnonzero(~crc_ok(h[:,v.info]))
    d=d[fail]; base=rank_metric(d[:,v.info],methods[0]["alpha"])
    rows=[]
    for m in methods:
        name=m["name"]; counts=records[name]
        stat=dict(comparisons=0,all_interval_bits=0,selected_bits=0,eligible_bits=0,promotions=0)
        samples=[]
        active=m["mode"] in ("Sign","E28") and promotion_enabled(m["min_bits"])
        off=m["mode"] in ("Sign","E28") and not active
        if active:
            for _ in range(9):
                start=time.perf_counter()
                v.promote(d,base,m["threshold"],m["min_bits"],binary=m["mode"]=="E28")
                samples.append((time.perf_counter()-start)*1000)
            order,stat=v.promote(d,base,m["threshold"],m["min_bits"],binary=m["mode"]=="E28",collect=True)
            n=min(20,len(d))
            assert np.array_equal(order[:n],direct_reference(d[:n],base[:n],v,m["threshold"],m["min_bits"],m["mode"]=="E28"))
        ts={k:float(np.median([r[k] for r in times[name]])) for k in times[name][0]}
        sc_frames=len(truth)+counts["retries"]
        f_g=(N//2)*(N.bit_length()-1)*sc_frames
        rows.append(dict(snr=snr,seed=seed,method=name,mode=m["mode"],alpha=m["alpha"],
                         budget=m.get("budget",T),omega=m.get("omega",1),
                         threshold=m["threshold"] if active else ("off" if off else ""),
                         min_bits=m["min_bits"] if active else ("off" if off else ""),
                         pool=m["pool"] or K_TOT,**counts,**ts,
                         verification_only_ms=float(np.median(samples)) if samples else 0.,
                         **stat,full_rank_scores=len(fail)*K_TOT,
                         ranked_candidates=len(fail)*(m["pool"] or K_TOT),
                         frozen_llr_recorded=len(truth)*len(v.frozen_positions) if active else 0,
                         sign_values_extracted=len(fail)*len(v.frozen_positions) if active else 0,
                         prefix_adds=len(fail)*len(v.frozen_positions) if m["mode"]=="Sign" else 0,
                         selected_sign_gathers=stat["eligible_bits"] if m["mode"]=="E28" else 0,
                         sc_frame_decodes=sc_frames,sc_f_updates=f_g,sc_g_updates=f_g))
    return rows, detailed, outcomes


def summarize(rows):
    out=[]
    for snr in sorted(set(r["snr"] for r in rows)):
        group=[r for r in rows if r["snr"]==snr]
        for name in dict.fromkeys(r["method"] for r in group):
            rr=[r for r in group if r["method"]==name]
            fields=("snr","method","mode","alpha","budget","omega","threshold","min_bits","pool")
            row={k:rr[0][k] for k in fields}
            for k in rr[0]:
                if k not in fields and k!="seed":
                    row[k]=sum(r[k] for r in rr)
            row["max_attempts"]=max(r["max_attempts"] for r in rr)  # lớn nhất, không cộng qua seed
            row["top1_pct"]=100*row["top1"]/row["top1_den"] if row["top1_den"] else 0.
            row["top10_pct_diagnostic"]=100*row["top10"]/row["top1_den"] if row["top1_den"] else 0.
            for k in (*BUDGETS,4,10):
                row[f"bler_t{k}_pct"]=100*row[f"bler_errors_t{k}"]/row["n_frames"]
            row["bler_final_pct"]=100*row["bler_errors_final"]/row["n_frames"]
            row["bler_sc_only_pct"]=100*row["initial_bad"]/row["n_frames"]
            row["avg_extra_attempts_per_frame"]=row["retries"]/row["n_frames"]
            row["avg_extra_attempts_per_crc_fail"]=row["retries"]/row["crc_fail"] if row["crc_fail"] else 0.
            row["selected_bit_reduction_pct"]=100*(1-row["selected_bits"]/row["all_interval_bits"]) if row["all_interval_bits"] else 0.
            out.append(row)
    for r in out:
        ref=next(s for s in out if s["snr"]==r["snr"] and s["method"]=="MetricFull")
        r["gain_top1_pp"]=r["top1_pct"]-ref["top1_pct"]
        r["retry_reduction_pct"]=100*(1-r["retries"]/ref["retries"]) if ref["retries"] else 0.
        r["cpu_time_change_pct_diagnostic_only"]=100*(r["time_total_ms"]/ref["time_total_ms"]-1)
    return out


def ablation_summary(summary, paired):
    """Ablation chính: E28 vs SignTuned (mỗi bên tự hiệu chỉnh). SignMatched là phụ."""
    rows=[]
    def test(snr, ref):
        return next(r for r in paired if float(r["snr"])==snr and r["reference"]==ref
                    and r["method"]=="E28" and r["outcome"]=="top1")
    for snr in sorted(set(r["snr"] for r in summary)):
        e=next(r for r in summary if r["snr"]==snr and r["method"]=="E28")
        tuned=next(r for r in summary if r["snr"]==snr and r["method"]=="SignTuned")
        matched=next(r for r in summary if r["snr"]==snr and r["method"]=="SignMatched")
        full=next(r for r in summary if r["snr"]==snr and r["method"]=="MetricFull")
        tt=test(snr,"SignTuned"); tm=test(snr,"SignMatched")
        rows.append(dict(snr=snr,alpha=e["alpha"],e28_threshold=e["threshold"],e28_min_bits=e["min_bits"],
                         signtuned_threshold=tuned["threshold"],signtuned_min_bits=tuned["min_bits"],
                         full_top1_pct=full["top1_pct"],signtuned_top1_pct=tuned["top1_pct"],
                         signmatched_top1_pct=matched["top1_pct"],e28_top1_pct=e["top1_pct"],
                         binary_gain_vs_tuned_pp=e["top1_pct"]-tuned["top1_pct"],
                         wins_vs_tuned=tt["wins"],losses_vs_tuned=tt["losses"],
                         p_exact_vs_tuned=tt["p_exact"],p_holm_primary_vs_tuned=tt["p_holm_primary"],
                         binary_gain_vs_matched_pp=e["top1_pct"]-matched["top1_pct"],
                         wins_vs_matched=tm["wins"],losses_vs_matched=tm["losses"],
                         p_exact_vs_matched=tm["p_exact"],
                         e28_all_interval_bits=e["all_interval_bits"],e28_selected_bits=e["selected_bits"],
                         selected_bit_reduction_pct=e["selected_bit_reduction_pct"],
                         e28_eligible_sign_gathers=e["selected_sign_gathers"],
                         signtuned_prefix_adds=tuned["prefix_adds"],
                         full_retries=full["retries"],signtuned_retries=tuned["retries"],e28_retries=e["retries"]))
    return rows


V3_METHODS = ("MetricFull","SignMatched","E28","SignTuned","MetricPool32")
DSCF_PAIRS = (("DSCFv1","MetricFull",("BLER_T10",)),
              ("DSCFv1","E28",("top1","BLER_T1","BLER_T10")),
              ("MetricFull","DSCF2_T10",("BLER_T10",)),
              ("DSCF2_T10","E28",("BLER_T3","BLER_T10")))


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    # Allocate distinct seeds across SNR points (not used in v1/E28 historical tests).
    # A changed SNR uses an independent message/noise realization.
    seed_plan={str(snr):dict(calibration=args.seed_base+10*i,
                             test=[args.seed_base+10*i+1,args.seed_base+10*i+2])
               for i,snr in enumerate(args.snrs)}
    assert len(set(x for d in seed_plan.values() for x in [d["calibration"],*d["test"]]))==3*len(args.snrs)
    info,frozen=build_info_set()
    start=time.perf_counter(); v=FrozenVerifier(info,frozen)
    lut_ms=(time.perf_counter()-start)*1000
    ga=self_test(info,frozen,v)
    setup=dict(N=N,K_MSG=K_MSG,CRC_LEN=CRC_LEN,CRC_POLY=hex(CRC_POLY),
               RATE=RATE,design_EbN0_db=DESIGN_EBN0_DB,seed_plan=seed_plan,
               min_frames_per_test_seed=args.frames,min_cal_frames_per_snr=args.cal_frames,
               cal_min_crc_fail=args.cal_min_fail,test_min_crc_fail_per_snr=args.test_min_fail,
               max_frames_per_set=args.max_frames,
               extra_chunk_seeds="np.random.SeedSequence([seed, c]), c=1,2,...; first chunk = default_rng(seed) as v2",
               repeats=args.repeats,top=TOP,budget=T,alpha_grid=ALPHAS,
               threshold_grid=THRESHOLDS,min_bits_grid=MIN_BITS,
               no_promotion=(1.,NO_PROMOTION_MIN_BITS),
               primary="Top1 E28 vs MetricFull and E28 vs SignTuned per SNR where E28 promotion is enabled; Holm across these tests only",
               key_secondary="Top1 SignTuned vs MetricFull (frozen-sign evidence without binary filter)",
               exploratory="Other pairwise Top1 and BLER(T1-T3) exact McNemar; Holm across every pairwise test",
               pair_orientation="whenever E28 is in a pair it is the 'method' column; wins = method correct, reference wrong",
               baseline="full information-bit M_alpha single-flip SCFlip (= D-SCFlip omega=1, T=10)",
               dscf_methods="DSCFv1: pool32, alpha=0.5 (E28 v1 baseline). DSCF{omega}_T{T}: dynamic D-SCFlip, shared calibrated alpha (paper: alpha model from SC WER; here Top-1 calibration), min-sum SC",
               dscf_list=args.dscf_list,
               dscf_family="McNemar: DSCFv1 vs MetricFull [BLER_T10]; DSCFv1 vs E28 [top1, BLER_T1, BLER_T10]; MetricFull vs DSCF2_T10 [BLER_T10]; DSCF2_T10 vs E28 [BLER_T3, BLER_T10]; Holm within this family",
               objective="maximize calibration Top1, shared alpha; independent sign/E28 thresholds + matched-sign ablation",
               timing="DIAGNOSTIC ONLY, not used for conclusions: CPU NumPy batch time varies ~30% between runs; use operation counts",
               lut_setup_ms=lut_ms,lut_bytes=v.lut.nbytes+v.count.nbytes,
               ga_diagnostic=ga,numpy=np.__version__,platform=platform.platform(),python=platform.python_version())
    (args.out/"setup.json").write_text(json.dumps(setup,indent=2),encoding="utf-8")
    calibration_rows=[]; all_rows=[]; all_times=[]; paired=[]; all_selected=[]; dscf_tests=[]
    for snr in args.snrs:
        plan=seed_plan[str(snr)]
        x,u,cal_meta=dataset_min_fail(plan["calibration"],snr,info,frozen,args.cal_frames,
                                      args.cal_min_fail,args.max_frames)
        cal,chosen=calibrate(x,u,v,frozen)
        calibration_rows.extend(dict(snr=snr,seed=plan["calibration"],**r) for r in cal)
        write_csv(args.out/"calibration.csv",calibration_rows)
        del x,u
        alpha=chosen["alpha"]; ce=chosen["E28"]; cs=chosen["Sign"]
        all_selected.append(dict(snr=snr,alpha=alpha,calibration_frames=cal_meta["frames"],
                                 calibration_fail=chosen["n"],base_top1=chosen["base_top1"],
                                 e28_threshold=ce["threshold"],e28_min_bits=ce["min_bits"],e28_top1=ce["top1"],
                                 sign_threshold=cs["threshold"],sign_min_bits=cs["min_bits"],sign_top1=cs["top1"],
                                 e28_promotion_enabled=promotion_enabled(ce["min_bits"]),
                                 signtuned_promotion_enabled=promotion_enabled(cs["min_bits"])))
        write_csv(args.out/"selected_params.csv",all_selected)
        print("\nLOCKED SNR",snr,"parameters",all_selected[-1],flush=True)
        # Parameters are locked here, independent of all test frames.
        methods=[dict(name="MetricFull",mode="Metric",alpha=alpha,threshold=None,min_bits=None,pool=None),
                 dict(name="SignMatched",mode="Sign",alpha=alpha,threshold=ce["threshold"],min_bits=ce["min_bits"],pool=None),
                 dict(name="E28",mode="E28",alpha=alpha,threshold=ce["threshold"],min_bits=ce["min_bits"],pool=None),
                 dict(name="SignTuned",mode="Sign",alpha=alpha,threshold=cs["threshold"],min_bits=cs["min_bits"],pool=None),
                 dict(name="MetricPool32",mode="Metric",alpha=alpha,threshold=None,min_bits=None,pool=LEGACY_POOL),
                 dict(name="DSCFv1",mode="Metric",alpha=ALPHA_V1,threshold=None,min_bits=None,pool=LEGACY_POOL)]
        for omega,budget in args.dscf_list:
            methods.append(dict(name=f"DSCF{omega}_T{budget}",mode="DSCF",alpha=alpha,threshold=None,
                                min_bits=None,pool=None,budget=budget,omega=omega))
        acc={m["name"]:{} for m in methods}
        per_seed_fail=-(-args.test_min_fail//len(plan["test"]))
        for seed in plan["test"]:
            x,u,test_meta=dataset_min_fail(seed,snr,info,frozen,args.frames,per_seed_fail,args.max_frames)
            print("TEST DATA",snr,seed,test_meta,flush=True)
            rows,detailed,oc=measure_seed(x,u,seed,snr,methods,v,frozen,args.repeats)
            all_rows.extend(rows); all_times.extend(detailed)
            for name,ob in oc.items():
                for key,val in ob.items():
                    acc[name].setdefault(key,[]).append(val)
            print("TEST",snr,seed,[(r["method"],r["top1"],r["top1_den"],r["retries"]) for r in rows],flush=True)
            write_csv(args.out/"by_seed.csv",all_rows); write_csv(args.out/"timing_runs.csv",all_times)
            del x,u
        for name in acc:
            acc[name]={k:np.concatenate(vs) for k,vs in acc[name].items()}
        e28_on=promotion_enabled(ce["min_bits"])
        for a,b in combinations([n for n in acc if n in V3_METHODS],2):
            if a=="E28":
                a,b=b,a  # E28 luôn ở cột method khi có mặt trong cặp
            for metric in ("top1",*(f"BLER_T{k}" for k in BUDGETS)):
                primary=(metric=="top1" and b=="E28" and a in ("MetricFull","SignTuned") and e28_on)
                key_secondary=(metric=="top1" and a=="MetricFull" and b=="SignTuned")
                r=mcnemar(acc[a][metric],acc[b][metric])
                paired.append(dict(snr=snr,reference=a,method=b,outcome=metric,primary=primary,
                                   key_secondary=key_secondary,e28_promotion_enabled=e28_on,
                                   **r,p_holm_all=0.,p_holm_primary=""))
        print("PAIR checks T>=4 vs full (same top4 set; CRC collisions can differ):",
              {name:{k:int((acc[name][k]!=acc["MetricFull"][k]).sum()) for k in ("good_T4","good_T10")}
               for name in ("E28","SignMatched","SignTuned")},flush=True)
        for ref,meth,outcomes in DSCF_PAIRS:
            if ref in acc and meth in acc:
                for metric in outcomes:
                    r=mcnemar(acc[ref][metric],acc[meth][metric])
                    dscf_tests.append(dict(snr=snr,reference=ref,method=meth,outcome=metric,**r,p_holm_dscf=0.))
        del acc
    holm(paired,out="p_holm_all")
    holm([r for r in paired if r["primary"]],out="p_holm_primary")
    write_csv(args.out/"mcnemar.csv",paired)
    holm(dscf_tests,out="p_holm_dscf")
    write_csv(args.out/"dscf_tests.csv",dscf_tests)
    summary=summarize(all_rows)
    write_csv(args.out/"summary.csv",summary)
    write_csv(args.out/"ablation_binary.csv",ablation_summary(summary,paired))
    for r in summary:
        print(f'{r["snr"]:3.1f} {r["method"]:14s} Top1={r["top1_pct"]:6.2f}% ({r["top1"]}/{r["top1_den"]}) '
              f'BLER1={r["bler_t1_pct"]:5.2f}% BLER2={r["bler_t2_pct"]:5.2f}% BLER3={r["bler_t3_pct"]:5.2f}% '
              f'BLERfinal={r["bler_final_pct"]:6.3f}% (T={r["budget"]}) '
              f'att/frame={r["avg_extra_attempts_per_frame"]:.3f}',flush=True)
    for r in dscf_tests:
        print(f'DSCF-FAMILY: {r["snr"]} dB {r["reference"]} vs {r["method"]} [{r["outcome"]}]: '
              f'wins {r["wins"]} / losses {r["losses"]}, gain {r["gain_pp"]:+.3f} pp, '
              f'p={r["p_exact"]:.3g}, p_holm_dscf={r["p_holm_dscf"]:.3g}',flush=True)
    for r in paired:
        if r["primary"] or r["key_secondary"]:
            tag="PRIMARY" if r["primary"] else "KEY-SECONDARY"
            print(f'{tag}: {r["snr"]} dB {r["reference"]} vs {r["method"]}: wins {r["wins"]} / losses {r["losses"]}, '
                  f'gain {r["gain_pp"]:+.2f} pp, p={r["p_exact"]:.3g}, p_holm_primary={r["p_holm_primary"]}, '
                  f'p_holm_all={r["p_holm_all"]:.3g}',flush=True)
    for r in paired:
        if r["outcome"]=="top1" and r["method"]=="E28" and r["reference"] in ("MetricFull","SignTuned") and not r["e28_promotion_enabled"]:
            print(f'NOT APPLICABLE: {r["snr"]} dB {r["reference"]} vs E28 (calibration tắt promotion, E28 = MetricFull)',flush=True)
    if not args.no_plot:
        plot_results(args.out,summary)
    print("Kết quả:",args.out.resolve(),flush=True)


def plot_results(out,summary):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names=list(dict.fromkeys(r["method"] for r in summary))
    fig,ax=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    for m in names:
        rr=[r for r in summary if r["method"]==m]
        x=[r["snr"] for r in rr]
        ax[0].semilogy(x,[max(r["bler_final_pct"],1e-3) for r in rr],marker="o",label=f'{m} (T={rr[0]["budget"]})')
        ax[1].semilogy(x,[max(r["avg_extra_attempts_per_frame"],1e-4) for r in rr],marker="o",label=m)
    sc=[r for r in summary if r["method"]=="MetricFull"]
    ax[0].semilogy([r["snr"] for r in sc],[r["bler_sc_only_pct"] for r in sc],"k--",label="SC (không lật)")
    ax[0].set(xlabel="Eb/N0 (dB)",ylabel="BLER cuối (%)"); ax[1].set(xlabel="Eb/N0 (dB)",ylabel="Số lần giải mã thêm / frame")
    for a_ in ax: a_.grid(alpha=.25,which="both")
    ax[0].legend(fontsize=7)
    fig.savefig(out/"comparison.png",dpi=160); plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",type=int,default=6000)
    p.add_argument("--cal-frames",type=int,default=6000)
    p.add_argument("--repeats",type=int,default=1,help="Số lần lặp (chỉ kiểm tra tái lập; thời gian không dùng để kết luận)")
    p.add_argument("--dscf",type=str,default="2:10,2:50,3:400",
                   help="Danh sách D-SCFlip dạng omega:T, cách nhau dấu phẩy; 'none' để tắt")
    p.add_argument("--snrs",type=float,nargs="+",default=[1.5,2.,2.5])
    p.add_argument("--seed-base",type=int,default=24121801)
    p.add_argument("--cal-min-fail",type=int,default=1000,help="Số frame CRC-fail tối thiểu cho calibration mỗi SNR")
    p.add_argument("--test-min-fail",type=int,default=1000,help="Số frame CRC-fail tối thiểu cho test mỗi SNR (chia đều các seed)")
    p.add_argument("--max-frames",type=int,default=60000,help="Trần số frame cho mỗi tập calibration hoặc mỗi seed test")
    p.add_argument("--out",type=Path,default=Path("E28_v3_1_results"))
    p.add_argument("--no-plot",action="store_true")
    args=p.parse_args(argv)
    if min(args.frames,args.cal_frames,args.repeats)<1 or not np.isfinite(args.snrs).all() or len(set(args.snrs))!=len(args.snrs):
        p.error("frames/cal-frames/repeats phải dương, SNR hữu hạn và không trùng")
    if min(args.cal_min_fail,args.test_min_fail)<0 or args.max_frames<max(args.frames,args.cal_frames):
        p.error("min-fail phải >= 0 và max-frames >= frames, cal-frames")
    try:
        args.dscf_list=[] if args.dscf.strip().lower()=="none" else \
            [tuple(int(z) for z in item.split(":")) for item in args.dscf.split(",") if item.strip()]
        assert all(len(t)==2 and t[0]>=1 and t[1]>=1 for t in args.dscf_list)
    except (ValueError,AssertionError):
        p.error("--dscf phải có dạng omega:T, ví dụ 2:10,2:50,3:400")
    run(args)


if __name__=="__main__":
    COLAB_ARGS=[]  # Chạy nhanh: ["--frames","300","--cal-frames","300","--repeats","1"]
    main(COLAB_ARGS if "ipykernel" in sys.modules else None)
