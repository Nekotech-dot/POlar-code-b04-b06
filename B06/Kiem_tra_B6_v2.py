"""B6 | Chạy bằng Python 3.9+ hoặc dán cả tệp vào một ô Colab.
Tạo bảng từ số tổng hợp do nhóm B6 cung cấp. Không mô phỏng lại kênh,
không huấn luyện mô hình và không chạy OpenLane. Chỉ dùng thư viện chuẩn.
"""
import csv
from math import sqrt, isfinite
from statistics import NormalDist, mean, pstdev
from pathlib import Path

N = 3088
# Tỷ lệ đã làm tròn trong bảng nhóm. N < 10.000 nên suy ra được số đếm duy nhất.
HIT = {"H1": (.1263, .4407), "H4": (.1797, .4913),
       "B6": (.2532, .5259), "H2m": (.2778, .5350)}
PAIRS = {"H1": (293, 30), "H4": (141, 34), "H2m": (14, 42)}
BLER = [(1., .698, .699), (1.5, .256, .264), (2., .0388, .0390),
        (2.5, .00227, .00247), (3., .000167, .000167), (3.5, .0000133, .0000133)]
SEEDS = {0: .4197, 42: .4280, 123: .4273}

def wilson(k, n):
    z = NormalDist().inv_cdf(.975)
    p = k/n
    center = p + z*z/(2*n)
    half = z * sqrt(p*(1-p)/n + z*z/(4*n*n))
    return ((center-half)/(1+z*z/n), (center+half)/(1+z*z/n))

def mcnemar_exact(b, c):
    n = b+c
    if abs(b-c)<=1: return 1.
    term=total=1
    for i in range(1,min(b,c)+1):
        term=term*(n-i+1)//i
        total+=term
    return min(1., 2*total/(2**n))

def holm(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    fixed = list(values)
    prior = 0.
    for j, i in enumerate(order):
        prior = min(1.,max(prior, (len(order)-j)*values[i]))
        fixed[i] = prior
    return fixed

def main():
    out = Path("bang_B6")
    out.mkdir(exist_ok=True)
    def write(name, cols, rows):
        with (out/name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(rows)
        print(name, *rows, sep="\n")
    h = []
    counts = {}
    for key, rates in HIT.items():
        for rank, rate in zip((1,10), rates):
            k = round(N*rate)
            assert round(k/N,4) == rate
            counts[key,rank] = k
            lo, hi = wilson(k, N)
            h.append([key,rank,k,N,round(k/N,8),round(lo,8),round(hi,8)])
    write("hit_wilson.csv", ["method","k","hits_reconstructed","n","rate","lower95","upper95"], h)
    tests = []
    for key,(b,c) in PAIRS.items():
        assert b-c == counts["B6",10]-counts[key,10]
        assert min(counts["B6",10]-b,N-counts["B6",10]-c) >= 0
        tests.append([key,b,c,b-c,round((b-c)*100/N,6),mcnemar_exact(b,c)])
    for row,adj in zip(tests,holm([r[-1] for r in tests])):
        row.append(adj)
    write("mcnemar.csv", ["vs","b","c","net","delta_pp","p_exact_2sided","p_holm_3"], tests)
    write("bler.csv", ["ebn0_db","bler_912","bler_208","delta","delta_pp"],
          [[s,a,b,round(b-a,10),round(100*(b-a),8)] for s,a,b in BLER])
    big,small = 12*32+32*16+16, 12*16+16
    print("MACs",big,small,"Giảm (%)",100*(1-small/big))
    print("Hit@1 trung bình và độ lệch chuẩn (ddof=0)",mean(SEEDS.values()),pstdev(SEEDS.values()))
    print("Kết quả tại",out.resolve())


def frame_tables(path):
    """Tùy chọn: CSV có một dòng cho MỖI khung/mô hình, kể cả khung qua SC.
    Cột split,ebn0_db,frame_id,method,crc_fail,errors_t1,errors_t3,errors_t10,
    good32,hit1,hit10. Các cột cờ là 0 hoặc 1. errors_t* = 1 khi bản tin sai.
    good32 là số nhãn đúng trong danh sách 32 của khung trượt CRC (0..32).
    Với khung qua CRC, đặt good32,hit1,hit10 bằng 0. Dùng frame_id duy nhất
    toàn cục (ví dụ mã băm dữ liệu kênh); dùng cùng ID ở mọi mô hình.
    Hit tính trên tập khung trượt CRC và riêng tập có nhãn đúng trong 32.
    Các mô hình phải được đo trên cùng khung. Chỉ so Hit với cùng danh sách 32.
    Dùng 'Full528' làm tên riêng cho đối chứng 528 vị trí, chỉ so BLER.
    Với Full528, đặt good32,hit1,hit10 bằng 0 cho mọi khung.
    Gọi: python Kiem_tra_B6_v2.py --frames frames.csv
    """
    from collections import defaultdict
    from itertools import combinations
    import sqlite3, tempfile
    out=Path('bang_B6')
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)
        db=sqlite3.connect(str(Path(tmp)/'frames.db'))
        try:
            db.execute('create table samples(id text, method text, sp text, sn real, cf int, e1 int, e3 int, e10 int, g int, h1 int, h10 int, primary key(id,method)) without rowid')
            names=defaultdict(set)
            with open(path,encoding="utf-8-sig",newline="") as f:
                for j,r in enumerate(csv.DictReader(f),2):
                    sp,sn,ident,m=r['split'].strip(),float(r['ebn0_db']),r['frame_id'].strip(),r['method'].strip()
                    cf,e1,e3,e10,g,h1,h10=[int(r[k]) for k in ('crc_fail','errors_t1','errors_t3','errors_t10','good32','hit1','hit10')]
                    if (not isfinite(sn) or not all((sp,ident,m)) or cf not in (0,1) or not 0<=e10<=e3<=e1<=1 or
                        not 0<=h1<=h10<=int(g>0) or not 0<=g<=32*cf or
                        (not cf and (e1!=e10)) or (m=='Full528' and g)):
                        raise ValueError(f'Dòng sai quy ước {j}')
                    names[sp,sn].add(m)
                    db.execute('insert into samples values(?,?,?,?,?,?,?,?,?,?,?)',(ident,m,sp,sn,cf,e1,e3,e10,g,h1,h10))
            if not names: raise ValueError('Không có dữ liệu')
            db.commit()
            with (stage/'theo_khung.csv').open('w',encoding='utf-8-sig',newline='') as f, (stage/'cap_bler.csv').open('w',encoding='utf-8-sig',newline='') as p, (stage/'cap_hit.csv').open('w',encoding='utf-8-sig',newline='') as q:
                wh=csv.writer(q); wh.writerow(['split','ebn0_db','A','B','k','only_A_hit','only_B_hit','p_exact','p_holm_all_in_split_snr'])
                hits=defaultdict(lambda:defaultdict(lambda:[0,0]))
                w=csv.writer(f); w.writerow(['split','ebn0_db','method','frames','crc_fail','fixable','coverage32','random_hit1_fail','hit1_n','hit10_n','hit1_fail','hit10_fail','hit1_fixable','hit10_fixable']+[f'{k}_T{t}' for t in (1,3,10) for k in ('errors','bler','lo95','hi95')])
                wp=csv.writer(p);wp.writerow(['split','ebn0_db','A','B','T','only_A_correct','only_B_correct','p_exact','p_holm_all_in_split_snr'])
                totals=defaultdict(lambda:defaultdict(lambda:[0]*9))
                pairs=defaultdict(lambda:defaultdict(lambda:[0,0]))
                def accumulate(group):
                    sp,sn,cf=group[0][2:5]
                    methods={r[1] for r in group}
                    if (methods!=names[sp,sn] or len({r[2:5] for r in group})!=1 or
                        len({r[8] for r in group if r[1]!='Full528'})>1 or
                        (not cf and len({r[5] for r in group})>1)):
                        raise ValueError('Khung trùng tập hoặc dữ liệu không ghép cặp: '+group[0][0])
                    for r in group:
                        a=totals[sp,sn][r[1]]
                        for i,v in enumerate([1,cf,int(r[8]>0),r[8],r[9],r[10],*r[5:8]]):a[i]+=v
                    for a,b in combinations(group,2):
                        if cf and 'Full528' not in (a[1],b[1]):
                            for i,k in enumerate([1,10],9):
                                hit=hits[sp,sn][a[1],b[1],k]
                                if a[i]!=b[i]:hit[1-a[i]]+=1
                        for i,t in enumerate([1,3,10],5):
                            ab=pairs[sp,sn][a[1],b[1],t]
                            if a[i]!=b[i]:ab[a[i]]+=1
                from itertools import groupby
                for _,group in groupby(db.execute('select * from samples order by id,method'),lambda r:r[0]):accumulate(list(group))
                def rate(a,b):return a/b if b else ''
                for (sp,sn),data in sorted(totals.items()):
                    for m,(n,c,k,g,h1,h10,*errors) in data.items():
                        row=[sp,sn,m,n,c]+([k,rate(k,c),rate(g,32*c),h1,h10,rate(h1,c),rate(h10,c),rate(h1,k),rate(h10,k)] if m!='Full528' else ['']*9)
                        for e in errors:row.extend([e,e/n,*wilson(e,n)])
                        w.writerow(row)
                    for pp,writer in [(pairs[sp,sn],wp),(hits[sp,sn],wh)]:
                        raw=[mcnemar_exact(*x) for x in pp.values()]
                        for (key,x),pr,adj in zip(pp.items(),raw,holm(raw)):
                            writer.writerow([sp,sn,*key,*x,pr,adj])
            for name in ['cap_bler.csv','cap_hit.csv','theo_khung.csv']:
                (stage/name).replace(out/name)
            print('Kết quả theo khung tại',out.resolve())
        finally:
            db.close()

if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='--frames':
        if len(sys.argv)!=3: raise SystemExit('python Kiem_tra_B6_v2.py --frames frames.csv')
        frame_tables(sys.argv[2])
    else:
        main()
