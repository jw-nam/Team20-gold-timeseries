# Team 20 — Real Rates & Gold Price: 코드·데이터

기말 발표 슬라이드와 최종 보고서(v5)의 숫자, 그리고 보고서 v12 14장 표 14-3의 괴리 갈아타기 전략 결과를 다시 만드는 코드와 데이터입니다.
아래 순서대로 실행하면 `results/`의 CSV와 `figures/`의 발표 그림이 다시 생성됩니다.
(2026-12-15 새 폴더에서 처음부터 다시 실행해 기존 결과와 소수점까지 같음을 확인했습니다.)

## 1. 환경

- Python 3.10 이상 (확인한 버전 3.13)
- 패키지: `pip install pandas numpy scipy statsmodels arch matplotlib`
  (확인한 버전: pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, statsmodels 0.15.0, arch 9.0.0, matplotlib 3.11.2)

## 2. 실행 순서

`code/` 폴더 안에서 실행합니다. 각 스크립트는 `../data`를 읽고 `../results`(그림은 `../figures`)에 씁니다.
먼저 5절의 빠진 자료를 `data/`에 넣고 `python t0_prepare_data.py`를 실행해 준비됐는지 확인하세요.

| 순서 | 파일 | 내용 | 시간 |
|---|---|---|---|
| 0 | `t0_prepare_data.py` | 빠진 자료 확인, FRED VIXCLS를 받아 두면 `data_merged.csv`에 VIX 열 추가 | 1초 |
| 1 | `t1_trackA.py` | 트랙 A(월간): 기본 회귀 재현, Bai–Perron 구조변화(부트스트랩 999회), 표본외 예측(월평균), R² 분해, 중앙은행·GPR, GARCH 구간 | 약 1분 |
| 2 | `t2_monthend_garch.py` | 월말 종가 기준 표본외 예측과 GARCH 구간 검정 | 약 10초 |
| 3 | `t3_trackB.py` | 트랙 B(일별): Johansen 공적분, VECM, 괴리 1·5·10일 예측, GARCH 진단 | 약 10초 |
| 4 | `t4_robustness_followup.py` | 분산 분해(F1), 이동창 표본외(F2), Gregory–Hansen(F3), 이동창 GARCH(F5) | 약 15초 |
| 5 | `t5_team_review_followup.py` | Clark–West(G1), 1 표준편차 민감도(G2), USDT 자료 출처별 공적분·예측(G3·G4) | 약 2초 |
| 6 | `t6_bp_block.py` | Bai–Perron p값의 블록 부트스트랩 민감도(G6). `t1_trackA.py`의 함수를 불러 씀 | 약 1분 15초 |
| 7 | `t7_presentation.py` | 발표용: 금리 총효과 vs 직접효과(P1), 분기 F 통계량 경로(P2), 발표 그림 7개 | 약 5초 |
| 8 | `t8_switching_strategy.py` | 트랙 B 갈아타기 전략(보고서 v12 표 14-3): 학습 구간 후보 14개 중 선택(S1), 평가 구간 성과(S2), 일별 포지션(S3), 전환 내역(S4), 포지션 그림 2개(c7·c8). 다른 스크립트와 독립이라 단독 실행 가능 | 약 5초 |

```bash
cd code
python t0_prepare_data.py
for f in t1_trackA t2_monthend_garch t3_trackB t4_robustness_followup t5_team_review_followup t6_bp_block t7_presentation t8_switching_strategy; do python $f.py; done
```

## 3. 발표 슬라이드 ↔ 결과 파일

| 슬라이드 | 숫자 | 파일 |
|---|---|---|
| 3 Data & Models | 117개월(60+57), 기본 회귀 | `A1_reproduce.csv` |
| 4 Structural Break | 분기 2022.01, supF 6.84, p 0.011, 95% CI 2021.03–2022.09 | `A2_bai_perron.csv`, `P2_bp_fseq.csv` |
|  | 블록 부트스트랩 p 0.006–0.058 | `G6_bp_block.csv` |
| 5 Total vs Direct | 총효과 −16.1 → −9.4, 직접효과 −16.0 → −4.2, 달러 경로 −5.2(55%) | `P1_total_vs_direct.csv`, `A1_reproduce.csv` |
|  | 1 표준편차(17bp) 기준 −2.7% → −0.7% | `G2_sensitivity_1sd.csv` |
| 6 R² | 분산 +8.13 = 계수 −3.51 + 공분산 +5.50 + 잔차 +6.13, 상관 0.07 → 0.58 | `F1_variance_decomp.csv`, `A4_r2_decomposition.csv` |
|  | GPR 8개 사양 비유의, 중앙은행 식별 불가 | `A4c_gpr.csv`, `A4b_central_bank.csv` |
| 7 Out-of-sample | 월말: 평균 0.981(p 0.11), AR(1) 0.994, 시차 거시 0.998 | `A3b_oos_monthend.csv`, `F2_rolling_oos.csv` |
|  | Clark–West 월말 p 0.49–0.93, 월평균 AR(1) 우위는 평균화 착시 | `G1_clark_west.csv`, `A3_oos_table.csv` |
|  | GARCH 사후 이탈 7/57(p 0.03) | `A5c_garch_dist_monthend.csv`, `F5_rolling_garch.csv` |
| 8 Track B | β≈1.03, GH ADF* −7.75, 괴리 5·10일 RW 대비 0.929·0.874 | `B1_johansen.csv`, `F3_gregory_hansen.csv`, `B3_gap_oos_table.csv` |
|  | 실제 USDT 구간에서도 유지, VECM≈AR(1) | `G3_johansen_vecm_by_source.csv`, `G4_gap_oos_by_source.csv` |
| 9 Switching Rule | 평가 구간(2023-12-07~) 연 +3.1%p, 8번 전환, 비용 46bp, P(≤0) 0.26 | `S2_switch_test.csv` (선택 규칙 행) |
|  | 같은 규칙의 학습 구간 연 +9.2%p, 12번 전환 | `S1_switch_train.csv` |
|  | 포지션 그림(평가 구간 / 전체 기간) | `figures/c8_positions_test.png`, `figures/c7_positions_full.png`, `S3_positions_250bp.csv` |

R²는 원 추정값 0.532/0.381(중간발표)과 재계산값 0.529/0.381(`A1_reproduce.csv`)이 소수 셋째 자리에서 달라서, 발표에는 0.53 → 0.38로 씁니다.

## 4. 만들지만 결론에 쓰지 않는 출력

코드가 계산은 하지만 검토 후 보고서·발표 주장에서 뺀 값입니다. 해석에 쓰지 마세요.

- `A4_r2_decomposition.csv`의 "반사실 R²" 행(0.80 등): 정의상 가상 R²라서 오해 소지가 있어 폐기. 진짜 사후 적용 R²는 `F1`의 −0.28.
- `A4b_central_bank.csv`의 중앙은행 연간 회귀 t값: N=12이고 2022 더미와 공선성이 있어 "식별 불가"로만 씀.
- `A2b_chow_split_HAC.csv`: 2022.01을 미리 정한 HAC 검정이라 구조변화 검정으로 쓰지 않음(검정은 Bai–Perron).
- `B1_vecm_alpha.csv`, `F4_alpha_GG_boot.csv`: 어느 시장이 괴리를 조정하는지(α)는 USDT 자료 출처에 따라 결론이 바뀌어 주장하지 않음.
- 갈아타기 전략(`t8`)의 초과수익 +3.1%p는 통계적으로 유의하지 않습니다(블록 부트스트랩 P(≤0) = 0.26). 발표와 보고서도 "수익을 낸다"가 아니라 "괴리가 1–2주 안에 줄어드는 경향은 있지만 매매 수익은 주장하지 않는다"로 씁니다.
- `S2_switch_test.csv`의 선택되지 않은 규칙 행(예: 고정 300bp +11.1%p)은 평가 구간을 보고 고른 값이 아니므로 성과 주장에 쓰지 마세요. 규칙 선택은 학습 구간 성과로만 합니다.

## 5. 데이터

이 공개 저장소에는 **다시 배포해도 되는 자료만** 넣었습니다. 나머지는 원 출처에서 직접 받아 `data/`에 넣은 뒤 `python t0_prepare_data.py`로 확인하세요. 받는 방법과 형식은 [`data/README.md`](data/README.md)에 있습니다.

| 파일 | 내용 | 출처 | 저장소 |
|---|---|---|---|
| `data_merged.csv` | 월평균 금(GOLD), 10년 TIPS 실질금리(REAL), BEI, 달러지수(USD), 2009–2026 | World Bank Pink Sheet(CC BY 4.0), FRED(DFII10·T10YIE·DTWEXBGS, 미국 정부 자료) | 포함 (VIX·BAA 열은 뺌) |
| `fred_monthly_avg_DFII10_DTWEXBGS.csv` | FRED 월평균 원자료(검증용) | FRED | 포함 (VIXCLS 열은 뺌) |
| `gpr_monthly_1985plus.csv` | 지정학 위험 지수 GPR | Caldara & Iacoviello (2022, AER), matteoiacoviello.com | 포함 (인용 필요) |
| VIX (`data_merged.csv`의 VIX 열) | CBOE 변동성 지수 월평균 | FRED VIXCLS (저작권 Cboe) | 제외 → `t0_prepare_data.py`가 붙임 |
| `gold_monthend_investing.csv` | 금 월말 종가 | Investing.com 월봉 | 제외 (이용약관상 재배포 금지) |
| `b0_daily_panel_2020-2026.csv` | 일별 KRX 금, PAXG, USDT, 환율, 괴리(gap, bp) | KRX 금시장, 업비트·바이낸스 | 제외 (거래소 시세 재배포 제한) |
| `wgc_central_bank_annual_tonnes.csv` | 중앙은행 연간 금 순매입(톤) | World Gold Council | 제외, `t1_trackA.py`가 코드 안의 인용값으로 만듦 |

`results/`와 `figures/`는 이 자료로 계산한 통계 결과라서 그대로 넣었습니다. 자료가 없어도 결과 파일로 발표·보고서 숫자를 확인할 수 있습니다.

`b0_daily_panel`의 `usdt_src` 열은 USDT 원화 가격의 출처를 표시합니다. 2023-12-06까지는 BTC 원화·달러 가격으로 추정한 대용치이고, 그 뒤는 실제 USDT 가격입니다.

## 보고서와 발표 자료

- `report/report_v12.pdf`, `report/report_v12.docx`: 최종 보고서 v12 (갈아타기 전략은 14장 표 14-3)
- `presentation/Team20_final_presentation.pptx`: 기말 발표본 (12장, 영어)

## 6. 갈아타기 전략 규칙 (`t8_switching_strategy.py`, 보고서 v12 14장)

| 항목 | 내용 |
|---|---|
| 괴리 | gap = ln(KRX 금 ÷ PAXG×USDT) × 10,000 (bp), `b0_daily_panel`의 `gap` 열 |
| 신호 | 편차 = 괴리 − 어제까지 20거래일 괴리 중앙값. 편차 ≥ +250bp면 KRX가 비싸므로 PAXG로, ≤ −250bp면 KRX로 100% 갈아탐. 그 사이는 그대로 보유 |
| 체결 | 신호 다음 날 종가. KRX → PAXG로 갈 때 첫날은 USDT 수익(업비트 원화 입금 후 24시간 출금 제한) |
| 비용 | 편도 46bp(KRX 온라인 31.24bp(VAT 포함) + 업비트 5bp + 바이낸스 10bp, 호가 스프레드 제외). 스트레스 60bp |
| 학습 / 평가 | 학습 2020-09 ~ 2023-12-06(USDT는 BTC 가격비 추정), 평가 2023-12-07 ~ 2026-12(실제 USDT) |
| 선택 | 후보 14개(고정 50–300bp, 왕복비용 92bp, 2×σ250, 10일 기대회복) 중 학습 구간 연 초과수익 1위 → 고정 250bp |
| 결과 | 평가 구간 8번 전환, KRX 금 계속 보유 대비 연 +3.1%p(60bp면 +2.6%p), P(≤0) = 0.26 |

스크립트는 실행 끝에 표 14-3 값(250bp 선택, 8회, +3.1%p, p 0.26, 60bp +2.6%p)과 같은지 `assert`로 확인합니다.
보고서 v12 원본 코드(`t9_split.py` + `strategy/fix_engine.py`)의 결과 `K3`·`K4`와 소수 넷째 자리까지 같고, 발표 슬라이드 그림에 쓴 일별 포지션 표와 1,529일 모두 같음을 확인했습니다(2026-12-17).
