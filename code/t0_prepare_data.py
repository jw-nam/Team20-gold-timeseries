"""재배포할 수 없어 저장소에서 뺀 자료를 채워 넣고 확인하는 스크립트 (2026-12-17).

공개 저장소에는 다시 배포해도 되는 자료만 들어 있습니다. 나머지는 각자 받아서 data/ 에 넣어야 합니다(data/README.md 참고).

1) data_merged.csv 에 VIX 열 추가
   FRED 에서 VIXCLS 월평균을 내려받아 data/VIXCLS.csv 로 저장한 뒤 이 스크립트를 실행하면
   data_merged.csv 에 VIX 열이 붙습니다(원래 묶음의 VIX 열과 같은 값임을 확인함).
   내려받는 주소: https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&fq=Monthly&fam=avg
2) 나머지 자료(gold_monthend_investing.csv, b0_daily_panel_2020-2026.csv)는 있는지만 확인합니다.
   wgc_central_bank_annual_tonnes.csv 는 t1_trackA.py 가 코드 안의 값으로 직접 만듭니다.
"""
import os, sys
import pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
m_path = os.path.join(D, "data_merged.csv")
m = pd.read_csv(m_path, index_col=0, parse_dates=True)

if "VIX" not in m.columns:
    v_path = os.path.join(D, "VIXCLS.csv")
    if os.path.exists(v_path):
        v = pd.read_csv(v_path, index_col=0, parse_dates=True).iloc[:, 0]
        v = pd.to_numeric(v, errors="coerce"); v.index = v.index.to_period("M").to_timestamp()
        m["VIX"] = v.reindex(m.index).round(2).values
        assert m.VIX.notna().all(), "VIXCLS.csv 에 2009-01 ~ 2026-09 월평균이 모두 있어야 합니다"
        m.to_csv(m_path); print("data_merged.csv 에 VIX 열 추가")
    else:
        print("VIX 없음: FRED VIXCLS 월평균을 data/VIXCLS.csv 로 저장하세요 (t1, t4–t7 에 필요)")

need = {
    "gold_monthend_investing.csv": "Investing.com 금 월봉(t2, t4, t5)",
    "b0_daily_panel_2020-2026.csv": "KRX 금·PAXG·USDT 일별 패널(t3, t4, t5, t8)",
}
missing = [f"  - {f}: {why}" for f, why in need.items() if not os.path.exists(os.path.join(D, f))]
ok = "VIX" in pd.read_csv(m_path, nrows=1).columns and not missing
print("모든 자료 준비됨" if ok else "없는 자료:\n" + "\n".join(missing))
sys.exit(0 if ok else 1)
