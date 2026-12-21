"""Cận trên Oracle (genie) trên đúng dữ liệu kiểm thử của E28 v3.1.
Oracle bậc 1: lật đúng first error thật (biết trước dữ liệu phát), giải mã SC lại 1 lần.
Oracle bậc 2: nếu vẫn sai, lật thêm first error mới của lần giải mã đó (tổng 2 bit), giải mã lại.
Đây là giới hạn tốt nhất mà mọi bộ SC-Flip lật <= 1 (hoặc <= 2) bit có thể đạt, kể cả khi xếp hạng hoàn hảo."""
import sys, json, argparse, csv
import numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import E28_Polar_v3_1 as E

def oracle(x, u, info, frozen):
    h, _ = E.sc_decode(x, frozen)
    ui = h[:, info]
    bad0 = (ui != u).any(1)
    crcfail = ~E.crc_ok(ui)
    fails = np.flatnonzero(crcfail)
    # first error of initial decode (only CRC-fail frames are flipped, like SC-Flip)
    fe = (ui[fails] != u[fails]).argmax(1)
    fm = np.zeros((len(fails), E.N), bool); fm[np.arange(len(fails)), info[fe]] = True
    h1, _ = E.sc_decode(x[fails], frozen, flip_mask=fm)
    ok1 = ~(h1[:, info] != u[fails]).any(1)
    # order 2
    rem = np.flatnonzero(~ok1)
    fe2 = (h1[rem][:, info] != u[fails][rem]).argmax(1)
    fm2 = fm[rem].copy(); fm2[np.arange(len(rem)), info[fe2]] = True
    h2, _ = E.sc_decode(x[fails][rem], frozen, flip_mask=fm2)
    ok2 = ok1.copy(); ok2[rem] = ~(h2[:, info] != u[fails][rem]).any(1)
    undetected0 = int((bad0 & ~crcfail).sum())
    return dict(n=len(u), sc_err=int(bad0.sum()), crc_fail=len(fails), sc_undetected=undetected0,
                oracle1_err=undetected0 + int((~ok1).sum()), oracle2_err=undetected0 + int((~ok2).sum()))

ap = argparse.ArgumentParser(); ap.add_argument("--setup", default="ket_qua_chinh/setup.json"); ap.add_argument("--out", default="oracle_main.csv")
a = ap.parse_args()
plan = json.load(open(a.setup))["seed_plan"]
info, frozen = E.build_info_set()
rows = []
for snr in (1.5, 2.0, 2.5):
    acc = {}
    for seed in plan[str(snr)]["test"]:
        x, u, meta = E.dataset_min_fail(seed, snr, info, frozen, 6000, 500, 60000)
        r = oracle(x, u, info, frozen)
        for k, v in r.items(): acc[k] = acc.get(k, 0) + v
    acc["snr"] = snr; rows.append(acc); print(acc, flush=True)
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
