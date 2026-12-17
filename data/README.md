# data/ — 받아서 넣어야 하는 자료

재배포 조건 때문에 아래 자료는 저장소에 없습니다. 같은 이름으로 이 폴더에 넣은 뒤 `cd code && python t0_prepare_data.py`를 실행하세요.

## 1. VIX (FRED VIXCLS 월평균)

1. https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&fq=Monthly&fam=avg 를 내려받습니다.
2. `data/VIXCLS.csv`로 저장합니다 (열: `observation_date`, `VIXCLS`).
3. `python t0_prepare_data.py` → `data_merged.csv`에 VIX 열이 붙습니다. 원래 묶음 값과 같음을 확인했습니다(2026-12-17).

## 2. `gold_monthend_investing.csv` (Investing.com 금 월봉)

Investing.com "금 선물 과거 데이터"에서 월간, 2009-01 ~ 2026-09를 한국어 화면으로 내려받은 CSV.
열: `"날짜","종가","시가","고가","저가","거래량","변동 %"` (UTF-8 BOM, 날짜 형식 `"2026- 09- 01"`, 숫자 천 단위 쉼표).

## 3. `b0_daily_panel_2020-2026.csv` (트랙 B 일별 패널)

열: `date,krx,paxg,usdt,usdt_src,ace,fx,w,gap,kimchi,krx_prem,rK,rP,rU`, 2020-09-01 ~ 2026-12, 1,529 거래일.

| 열 | 뜻 |
|---|---|
| `krx` | KRX 금시장 1g 종가(원) |
| `paxg` | PAXG 달러 가격(바이낸스, KRX 종가 시각에 맞춤) |
| `usdt` | USDT 원화 가격(업비트). `usdt_src`가 `btc_impl*`이면 BTC 원화÷BTC 달러로 추정한 값 |
| `ace` | ACE KRX금현물 ETF 종가(2022-11-23부터) |
| `fx` | 원/달러 환율 |
| `w` | PAXG×USDT를 1g 원화로 바꾼 값 |
| `gap` | ln(krx ÷ w) × 10,000 (bp) |
| `kimchi`, `krx_prem` | USDT 김치 프리미엄, KRX 금 프리미엄(bp). gap = krx_prem − kimchi |
| `rK`, `rP`, `rU` | KRX 금, PAXG×USDT, USDT의 일별 로그수익 |

이 파일은 팀 내부 원본 묶음(Team20_code)에 있습니다.

## 4. 포함된 자료의 출처 표기

- World Bank Commodity Price Data (Pink Sheet), CC BY 4.0
- FRED, Federal Reserve Bank of St. Louis: DFII10, T10YIE, DTWEXBGS
- Caldara, D. and M. Iacoviello (2022), "Measuring Geopolitical Risk," American Economic Review 112(4): 1194–1225
