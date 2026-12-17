"""트랙 B 갈아타기 전략 (보고서 v12 14장 표 14-3 재현, 2026-12-17).

KRX 금현물과 PAXG×USDT(원화 환산 국제 금) 사이에서 괴리가 크게 벌어지면 싼 쪽으로 100% 갈아타는 규칙.
  괴리 gap = ln(KRX ÷ PAXG×USDT) × 1e4 (bp), data/b0_daily_panel_2020-2026.csv 의 gap 열
  편차 dev = gap − (어제까지 20 거래일 괴리의 중앙값)
  dev ≥ +문턱 → KRX 가 비쌈 → PAXG 로,  dev ≤ −문턱 → KRX 가 쌈 → KRX 로,  그 사이는 그대로 보유
  체결: 신호 다음 날 종가(신호일 t, 보유 변경은 t+2 일 수익부터 = lag 2)
  비용: 편도 1 회 전환 46bp (KRX 온라인 31.24bp(VAT 포함) + 업비트 5bp + 바이낸스 10bp, 호가 스프레드 제외)
  출금 대기: KRX → PAXG 로 갈 때 첫날은 USDT 수익(업비트 원화 입금 후 24 시간 출금 제한)
  시작 보유 = PAXG

학습/평가 분할(고정): 학습 2020-09 ~ 2023-12-06 (USDT 는 BTC 가격비 추정), 평가 2023-12-07 ~ (실제 USDT)
  후보 14 개(고정 50–300bp 25bp 간격, 왕복비용 92bp, 2×σ250, 10 일 기대회복 > 92bp) 중
  학습 구간 연 초과수익(전략 − KRX 계속 보유, 연복리 %p)이 가장 큰 규칙 하나를 고르고 평가 구간만 보고.
  → 고정 250bp 선택. 평가 구간 8 번 전환, 연 +3.1%p, 이동 블록 부트스트랩 P(초과 ≤ 0) = 0.26 (비유의).

원래 v12 코드(code/t9_split.py 의 (2) 부분 + code/strategy/fix_engine.py, lab_engine.py)와 같은 계산을
외부 모듈 없이 이 파일 하나로 옮긴 것. 결과는 v12 의 results/K3_strategy_train.csv, K4_strategy_test.csv 와 같음.

출력
  ../results/S1_switch_train.csv      학습 구간 후보 14 개 성과와 선택 (= v12 K3)
  ../results/S2_switch_test.csv       평가 구간 성과, 비용 46/60bp, PAXG 계속 보유 (= v12 K4)
  ../results/S3_positions_250bp.csv   선택 규칙의 일별 괴리·편차·보유·전환·수익
  ../results/S4_switch_log.csv        전환 내역(신호일, 체결일, 방향, 신호 편차)
  ../figures/c7_positions_full.png    전체 기간 포지션 그림
  ../figures/c8_positions_test.png    평가 구간 포지션 그림
"""
import os, math
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
DD, RS, FG = (os.path.join(H, "..", s) for s in ("data", "results", "figures"))
os.makedirs(RS, exist_ok=True); os.makedirs(FG, exist_ok=True)

SPLIT = pd.Timestamp("2023-12-07")
COST = 46          # 편도 전환 비용 bp
STRESS = 60        # 비용 스트레스(+14bp, v12 표 14-3)
LAG = 2            # 신호 다음 날 종가 체결
MED_N = 20         # 기준선: 20 거래일 중앙값


# ---------------------------------------------------------------- 엔진
def baseline(gap, n=MED_N):
    """어제까지 n 일 괴리 중앙값 (최소 n//2 일)."""
    return pd.Series(gap).rolling(n, min_periods=max(5, n // 2)).median().shift(1).values


def positions(dev, th, start=1):
    """0 = KRX, 1 = PAXG. 문턱 밖으로 나갈 때만 바꿈."""
    th = np.broadcast_to(np.asarray(th, float), dev.shape); q = start; out = np.empty(len(dev), np.int8)
    for i, d in enumerate(dev):
        if d == d:
            if d <= -th[i]: q = 0
            elif d >= th[i]: q = 1
        out[i] = q
    return out


def run(D, th, cost=COST, lag=LAG, withdraw24=True, start=1):
    """일별 로그수익(비용 차감), 전환 여부, 보유, 편차."""
    dev = D.gap.values - baseline(D.gap.values)
    ps = positions(dev, th, start)
    h = np.r_[np.full(lag, start, np.int8), ps[:-lag]]
    sw = np.r_[False, h[1:] != h[:-1]]
    r = np.where(h == 0, D.rK.values, D.rP.values).astype(float)
    if withdraw24: r = np.where(sw & (h == 1), D.rU.values, r)
    return r - sw * cost / 1e4, sw, h, dev


def ann_ret(r, idx):
    """연복리 수익률(%)."""
    yrs = (idx[-1] - idx[0]).days / 365.25
    return (math.exp(np.sum(r)) ** (1 / yrs) - 1) * 100


def ex_geo(r, rb, idx): return ann_ret(r, idx) - ann_ret(rb, idx)
def per_year(idx): return len(idx) / ((idx[-1] - idx[0]).days / 365.25)


def mbb(d, per, B=4000, L=20, seed=1):
    """이동 블록 부트스트랩(블록 20 일): 연율 평균 초과수익 분포."""
    g = np.random.default_rng(seed); n = len(d); s = np.empty(B)
    for b in range(B):
        st = g.integers(0, n - L + 1, n // L + 1); ii = (st[:, None] + np.arange(L)).ravel()[:n]; s[b] = d[ii].mean() * per
    return s


# ---------------------------------------------------------------- 자료
D = pd.read_csv(os.path.join(DD, "b0_daily_panel_2020-2026.csv"), index_col=0, parse_dates=True)
assert np.allclose(np.log(D.krx).diff().iloc[1:], D.rK.iloc[1:], atol=1e-9)
assert np.allclose(np.log(D.w).diff().iloc[1:], D.rP.iloc[1:], atol=1e-9)
idx = D.index; rK = D.rK.values; trk, tek = idx < SPLIT, idx >= SPLIT

# ---------------------------------------------------------------- 후보 규칙
dev150 = pd.Series(run(D, 150)[3], idx)           # 편차는 문턱과 무관(σ·φ 계산용)
sd = dev150.shift(1).rolling(250, min_periods=120).std()
def _phi(x):
    x = x.dropna()
    return np.nan if len(x) < 120 else np.clip((x.values[1:] @ x.values[:-1]) / (x.values[:-1] @ x.values[:-1]), 0, 0.99)
ph = dev150.shift(1).rolling(250, min_periods=120).apply(_phi, raw=False)
cand = {f"고정 {t}bp": np.full(len(D), float(t)) for t in range(50, 301, 25)}
cand.update({"왕복비용 92bp": np.full(len(D), 92.), "2×σ250": (2 * sd).values, "10일 기대회복 > 92bp": (92 / (1 - ph ** 10)).values})
cand = {k: np.where(np.isnan(v), np.inf, v) for k, v in cand.items()}

# ---------------------------------------------------------------- 학습: 선택
rows = []
for nm, th in cand.items():
    r, sw, _, _ = run(D, th)
    rows.append(dict(규칙=nm, 학습_연초과수익=ex_geo(r[trk], rK[trk], idx[trk]), 학습_전환=int(sw[trk].sum())))
S1 = pd.DataFrame(rows); sel = S1.sort_values("학습_연초과수익", ascending=False).규칙.iloc[0]; S1["선택"] = S1.규칙 == sel

# ---------------------------------------------------------------- 평가: 보고
rows = []
for nm in [sel] + [k for k in cand if k != sel]:
    for c in ([COST, STRESS] if nm == sel else [COST]):
        r, sw, _, _ = run(D, cand[nm], c); dd = (r - rK)[tek]; bs = mbb(dd, per_year(idx[tek]))
        rows.append(dict(규칙=nm, 학습에서_선택=nm == sel, 비용_bp=c, 평가_전환=int(sw[tek].sum()),
                         평가_연초과수익=ex_geo(r[tek], rK[tek], idx[tek]), p_le0=(bs <= 0).mean()))
rows.append(dict(규칙="PAXG 계속 보유", 평가_연초과수익=ex_geo(D.rP.values[tek], rK[tek], idx[tek])))
S2 = pd.DataFrame(rows)

# ---------------------------------------------------------------- 선택 규칙 일별 포지션
r, sw, h, dev = run(D, cand[sel])
S3 = pd.DataFrame({"gap_bp": D.gap.values, "dev_bp": dev, "holding": np.where(h == 0, "KRX", "PAXG"),
                   "switch": sw, "ret_strategy": r, "ret_krx": rK}, index=idx); S3.index.name = "date"
ix = np.flatnonzero(sw)
S4 = pd.DataFrame({"신호일": idx[ix - LAG], "체결일_종가": idx[ix - 1], "새_보유_첫수익일": idx[ix], "방향": np.where(h[ix] == 1, "KRX→PAXG", "PAXG→KRX"),
                   "신호_편차bp": dev[ix - LAG], "구간": np.where(idx[ix] >= SPLIT, "평가", "학습")})
assert (S4.방향 != S4.방향.shift()).iloc[1:].all()  # 방향이 번갈아 나와야 함

def save(df, name, index=False): df.round({c: 4 for c in df.select_dtypes("number")}).to_csv(os.path.join(RS, name + ".csv"), index=index, encoding="utf-8-sig")
save(S1, "S1_switch_train"); save(S2, "S2_switch_test"); S3.to_csv(os.path.join(RS, "S3_positions_250bp.csv")); save(S4, "S4_switch_log")

pd.set_option("display.width", 200)
print(S1.round(3).to_string(index=False)); print(); print(S2.round(3).to_string(index=False)); print()
a = S2.iloc[0]
print(f"선택 규칙: {sel} | 학습 전환 {int(S1[S1.선택].학습_전환.iloc[0])}회 | 평가 전환 {int(a.평가_전환)}회, "
      f"연 초과 {a.평가_연초과수익:+.2f}%p, P(≤0) {a.p_le0:.3f}")

# v12 표 14-3 대조 (보고서 값: 250bp 선택, 평가 8 회, +3.1%p, p 0.26 / 60bp +2.6%p)
assert sel == "고정 250bp" and int(a.평가_전환) == 8 and round(a.평가_연초과수익, 1) == 3.1 and round(a.p_le0, 2) == 0.26
assert round(S2.iloc[1].평가_연초과수익, 1) == 2.6
print("v12 표 14-3 대조 통과")

# ---------------------------------------------------------------- 그림
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
NAVY = "#2B3A4C"; GOLD = "#C9A22C"; GRAY = "#8C94A3"; RED = "#B5523B"; GREEN = "#5B8A63"; INK = "#1C2230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": "#8C94A3", "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
                     "axes.grid": True, "grid.color": "#E6E6E6", "axes.axisbelow": True})

def figure(k, title, sub, fname):
    x = S3[k]; dd = x.index; sel_ix = [i for i in ix if k[i]]
    fig = plt.figure(figsize=(16, 9), dpi=125)
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 0.55, 2.2], hspace=0.18, left=0.08, right=0.98, top=0.83, bottom=0.08)
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    a1.plot(dd, x.dev_bp, color=NAVY, lw=0.9); th = float(sel.split()[1].rstrip("bp"))
    for s, lab in [(th, f"+{th:.0f}bp: KRX dear, move to PAXG"), (-th, f"-{th:.0f}bp: KRX cheap, move to KRX")]:
        a1.axhline(s, color=GRAY, ls="--", lw=1); a1.text(dd[-1], s + (25 if s > 0 else -25), lab, ha="right",
                                                         va="bottom" if s > 0 else "top", color=GRAY, fontsize=11,
                                                         bbox=dict(fc="white", ec="none", alpha=0.85, pad=1), zorder=4)
    for i in sel_ix:
        j = i - LAG; up = h[i] == 1
        a1.scatter(idx[j], dev[j] + (60 if up else -60), marker="v" if up else "^", s=110, color=RED if up else GREEN, zorder=3)
    a1.set_ylim(-1400, 1250); a1.set_ylabel("Gap vs. 20-day\nmedian (bp)")
    a1.legend(handles=[Line2D([], [], marker="v", ls="", color=RED, ms=11, label="Sell KRX, buy PAXG"),
                       Line2D([], [], marker="^", ls="", color=GREEN, ms=11, label="Sell PAXG, buy KRX")],
              loc="lower left", ncol=2, frameon=False)
    a2.fill_between(dd, 0, 1, where=(x.holding == "KRX").values, color=GOLD, step="post", lw=0)
    a2.fill_between(dd, 0, 1, where=(x.holding == "PAXG").values, color=NAVY, step="post", lw=0)
    a2.set_yticks([]); a2.set_ylabel("Holding", rotation=0, ha="right", va="center"); a2.grid(False); a2.set_xticklabels([])
    a2.legend(handles=[Patch(color=GOLD, label="100% KRX gold"), Patch(color=NAVY, label="100% PAXG")],
              loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2, frameon=False)
    nav_s = np.exp(np.cumsum(x.ret_strategy.values)); nav_k = np.exp(np.cumsum(x.ret_krx.values))
    a3.plot(dd, nav_s, color=GOLD, lw=2, label=f"Switching rule (after {COST}bp cost)"); a3.plot(dd, nav_k, color=GRAY, lw=1.6, label="Just hold KRX gold")
    a3.text(dd[-1], nav_s[-1], f" {nav_s[-1]:.2f}", color=GOLD, va="center", fontweight="bold"); a3.text(dd[-1], nav_k[-1], f" {nav_k[-1]:.2f}", color=GRAY, va="center")
    a3.set_ylabel("Value of 1 won"); a3.legend(loc="upper left", frameon=False)
    if k.all():
        for a in (a1, a2, a3): a.axvline(SPLIT, color=GRAY, ls=":", lw=1.2)
        a1.text(SPLIT, 1150, "  Test period starts", color=GRAY, va="top")
    for a in (a1, a2): a.sharex(a3)
    plt.setp(a1.get_xticklabels(), visible=False)
    fig.text(0.04, 0.94, title, fontsize=24, fontweight="bold", color=INK); fig.text(0.04, 0.895, sub, fontsize=14, color=GRAY)
    fig.text(0.04, 0.02, f"Computed by code/t8_switching_strategy.py from data/b0_daily_panel_2020-2026.csv "
             f"({sel.replace('고정 ', '')}, cost {COST}bp, trade at next day's close, 24h USDT hold). Matches report v12 Table 14-3.",
             fontsize=10, color=GRAY)
    fig.savefig(os.path.join(FG, fname)); plt.close(fig)

n_tr = int(sw[trk].sum()); n_te = int(sw[tek].sum())
figure(pd.Series(True, idx).values, "When the rule switched between Korean and global gold",
       f"Rule: move to the cheaper side when the gap is {sel.split()[1]} from its 20-day median. "
       f"{n_tr} switches in training, {n_te} in the test period", "c7_positions_full.png")
figure(tek, f"Test period: {n_te} switches, {a.평가_연초과수익:+.1f}pp a year over KRX gold",
       f"{SPLIT:%Y-%m-%d} to {idx[-1]:%Y-%m}, rule chosen in training only. Not significant: P(excess <= 0) = {a.p_le0:.2f}",
       "c8_positions_test.png")
print("그림 저장: figures/c7_positions_full.png, figures/c8_positions_test.png")
