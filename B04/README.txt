E28 v3.1 - ma nguon va ket qua (kem bao cao tien do B4-T02 v3.2)

Yeu cau: Python 3, numpy, scipy, pandas, matplotlib. Chay tu thu muc nay.

1) Ket qua chinh va kiem chung (moi lan ~3-3,5 phut):
   python E28_Polar_v3_1.py --seed-base 24121801 --out ket_qua_chinh
   python E28_Polar_v3_1.py --seed-base 26121801 --out ket_qua_kiem_chung
2) Can Oracle bac 1/bac 2 (muc 4.8, ~15 giay moi lan):
   python oracle_check.py --setup ket_qua_chinh/setup.json --out oracle_main.csv
   python oracle_check.py --setup ket_qua_kiem_chung/setup.json --out oracle_confirm.csv
3) Kiem tra phu AUC (muc 3.1b, tap hieu chinh lan chay chinh):
   python mag_check.py

oracle_main.csv / oracle_confirm.csv: ket qua da chay san (trung voi bao cao).
Du lieu khao sat muc 3.1a (E24_results, E26_results) khong nam trong goi nay.
