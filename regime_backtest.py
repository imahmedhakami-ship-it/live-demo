#!/usr/bin/env python3
"""
regime_backtest.py - اختبار تاريخي: الفيصل + سحابة الفريم الأكبر + فلتر اتجاه السوق كله، على أكثر من سوق.

الفكرة: كل بوتاتنا شراء بس، وأغلب الخسائر جت والسوق كله نازل. فنضيف فلتر: لا نشتري إلا إذا كان
"مؤشر السوق" فوق متوسط 50 يوم (على آخر شمعة يومية مكتملة).
  - كريبتو: المؤشر = البيتكوين. الإشارات 15 دقيقة، السحابة من فريم الساعة. آخر ~180 يوم، 20 عملة.
  - أسهم سعودية: المؤشر = تاسي (^TASI.SR). الإشارات ساعة، السحابة يومي. آخر ~سنتين، 20 سهم كبير.
  - أسهم أمريكية: المؤشر = SPY. الإشارات ساعة، السحابة يومي. آخر ~سنتين، 20 سهم كبير.
النسخ: A الفيصل لحاله | B + السحابة | C + اتجاه السوق | D + السحابة + اتجاه السوق.
الدخول بإغلاق شمعة الإشارة، خسارة 1$ عند الستوب، حد 500$، صفقة وحدة لكل رمز، الستوب أولًا إذا لمست الشمعة الاثنين.
الرسوم لكل جهة: كريبتو 0.1%، سعودي 0.15%، أمريكي 0.05%.
يكتب data/regime_backtest.txt. لا يغيّر أي بوت.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combo_backtest as cbt   # noqa: E402
import faisal_bot as fb        # noqa: E402
import ichimoku_bot as ib      # noqa: E402
import paper_bot as pb         # noqa: E402
from risk_bot import size_for  # noqa: E402

RISK, MAX_NOTIONAL, MAX_HOLD = 1.0, 500.0, 100
SMA_DAYS = 50
OUT = os.path.join(HERE, "data", "regime_backtest.txt")
SAUDI = ["2222.SR", "1120.SR", "2010.SR", "7010.SR", "1180.SR", "2082.SR", "1150.SR", "1211.SR", "2280.SR",
         "4190.SR", "1010.SR", "2020.SR", "4013.SR", "2350.SR", "4200.SR", "1060.SR", "4030.SR", "2310.SR",
         "4001.SR", "1050.SR"]
US = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "JPM", "V", "UNH", "XOM", "LLY", "JNJ",
      "WMT", "MA", "PG", "HD", "COST", "AMD"]


def htf_flag(ltf, htf, ltf_td, htf_td, fn):
    """لكل شمعة صغيرة: قيمة fn على آخر شمعة كبيرة مكتملة عند إغلاق الشمعة الصغيرة."""
    vals = fn(htf)
    close_h = (htf.index + htf_td).to_numpy()
    close_l = (ltf.index + ltf_td).to_numpy()
    k = np.searchsorted(close_h, close_l, side="right") - 1
    out = np.zeros(len(ltf), dtype=bool)
    ok = k >= 0
    out[ok] = vals[k[ok]]
    return out


def above_cloud(h):
    ich = ib.ichimoku(h)
    top = np.maximum(ich["span_a"].to_numpy(), ich["span_b"].to_numpy())
    return h["close"].to_numpy() > top


def above_sma(d):
    return (d["close"] > d["close"].rolling(SMA_DAYS).mean()).to_numpy()


def simulate(df, s):
    lo, hi, cl = df["low"].to_numpy(), df["high"].to_numpy(), df["close"].to_numpy()
    for i in range(s["t"] + 1, len(df)):
        if lo[i] <= s["stop"]:
            return s["stop"], i
        if hi[i] >= s["target"]:
            return s["target"], i
        if i - s["t"] >= MAX_HOLD:
            return float(cl[i]), i
    return None, None


def run(df, sigs, mask, fee):
    rows, busy = [], -1
    for s in sigs:
        if s["t"] <= busy or not mask[s["t"]]:
            continue
        px, j = simulate(df, s)
        if px is None:
            continue
        q = size_for(s["entry"], s["stop"], RISK, MAX_NOTIONAL)
        gross = (px - s["entry"]) * q
        fees = (s["entry"] + px) * q * fee
        rows.append(dict(time=df.index[s["t"]], gross=gross, fees=fees, pnl=gross - fees))
        busy = j
    return rows


def stats(t):
    if t.empty:
        return "لا صفقات"
    w, l = t[t.pnl > 0], t[t.pnl <= 0]
    pf = w.pnl.sum() / -l.pnl.sum() if l.pnl.sum() < 0 else float("inf")
    return (f"صفقات={len(t)} | نجاح={len(w) / len(t):.0%} | صافي={t.pnl.sum():+.2f}$ (متوسط {t.pnl.mean():+.3f}R)"
            f" | PF={pf:.2f} | قبل الرسوم={t.gross.sum():+.2f}$ | رسوم={t.fees.sum():.2f}$")


def market(label, symbols, load_ltf, load_htf, bench_daily, ltf_td, htf_td, fee):
    res = {k: [] for k in "ABCD"}
    regime_share = []
    for sym in symbols:
        try:
            df, h = load_ltf(sym), load_htf(sym)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
            continue
        if len(df) < 400 or len(h) < 80:
            print(f"تخطي {sym}: بيانات قليلة ({len(df)}/{len(h)})")
            continue
        sigs = cbt.signals(df)
        cloud = htf_flag(df, h, ltf_td, htf_td, above_cloud)
        regime = htf_flag(df, bench_daily, ltf_td, pd.Timedelta(days=1), above_sma)
        regime_share.append(regime.mean())
        allow = np.ones(len(df), dtype=bool)
        for k, m in (("A", allow), ("B", cloud), ("C", regime), ("D", cloud & regime)):
            res[k] += run(df, sigs, m, fee)
        print(label, sym, len(sigs), "إشارة")
    names = {"A": "الفيصل لحاله", "B": "+ السحابة", "C": "+ اتجاه السوق", "D": "+ السحابة + اتجاه السوق (البوت الجديد)"}
    L = [f"== {label} | رموز: {len(regime_share)} | نسبة الوقت اللي السوق فيه صاعد: {np.mean(regime_share) if regime_share else 0:.0%}"]
    for k, n in names.items():
        t = pd.DataFrame(res[k])
        L.append(f"{k}) {n}: {stats(t)}")
        if k == "D" and not t.empty:
            t = t.sort_values("time")
            m = len(t) // 2
            L.append(f"   النص الأول: {stats(t.iloc[:m])}")
            L.append(f"   النص الثاني: {stats(t.iloc[m:])}")
    L.append("")
    print("\n".join(L))
    return L


def main():
    L = ["اختبار تاريخي: الفيصل + سحابة الفريم الأكبر + فلتر اتجاه السوق (المؤشر فوق متوسط 50 يوم)، شراء فقط",
         "خسارة 1$ عند الستوب، صفقة وحدة لكل رمز.", ""]
    btc_d = fb.load_ccxt(pb.EXCHANGE, "BTC/USDT", "1d", 400)
    L += market("كريبتو (15 دقيقة، سحابة الساعة، مؤشر البيتكوين، ~180 يوم)", pb.SYMBOLS,
                lambda s: fb.load_ccxt(pb.EXCHANGE, s, "15m", 17280),
                lambda s: fb.load_ccxt(pb.EXCHANGE, s, "1h", 4600),
                btc_d, pd.Timedelta(minutes=15), pd.Timedelta(hours=1), 0.001)
    tasi = fb.load_yf("^TASI.SR", "1d", "5y")
    L += market("أسهم سعودية (ساعة، سحابة يومية، مؤشر تاسي، ~سنتين)", SAUDI,
                lambda s: fb.load_yf(s, "1h", "730d"), lambda s: fb.load_yf(s, "1d", "5y"),
                tasi, pd.Timedelta(hours=1), pd.Timedelta(days=1), 0.0015)
    spy = fb.load_yf("SPY", "1d", "5y")
    L += market("أسهم أمريكية (ساعة، سحابة يومية، مؤشر SPY، ~سنتين)", US,
                lambda s: fb.load_yf(s, "1h", "730d"), lambda s: fb.load_yf(s, "1d", "5y"),
                spy, pd.Timedelta(hours=1), pd.Timedelta(days=1), 0.0005)
    txt = "\n".join(L)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
