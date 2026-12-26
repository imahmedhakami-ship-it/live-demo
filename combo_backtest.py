#!/usr/bin/env python3
"""
combo_backtest.py - اختبار تاريخي لدمج: إشارات الفيصل (ts، شراء، 15 دقيقة) + فلتر سحابة إيشيموكو على فريم الساعة
+ معالجة مشكلة الهدف القريب (الهدف أقرب من الستوب).

النسخ:
  A  الفيصل ts كما هو (مثل risk_bot)
  B  A + فلتر سحابة الساعة (مثل cloud_bot)
  C  A مع تخطي الصفقات اللي هدفها أقل من 1.5 ضعف الستوب
  D  B مع تخطي الصفقات اللي هدفها أقل من 1.5 ضعف الستوب
  E  B مع إبعاد الهدف: إذا كان أقل من 1.5R يصير 1.5R
  F  A مع إبعاد الهدف إلى 1.5R
كل النسخ: الدخول بإغلاق شمعة الإشارة، خسارة 1$ عند الستوب، رسوم 0.1% لكل جهة، حد 500$، صفقة وحدة لكل عملة،
الستوب أولًا إذا لمست الشمعة الاثنين، خروج بعد MAX_HOLD شمعة.
يكتب النتيجة في data/combo_backtest.txt. لا يغيّر أي بوت.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import all3_bot as a3          # noqa: E402
import combo_bot as cb         # noqa: E402
import faisal_bot as fb        # noqa: E402
import ichimoku_bot as ib      # noqa: E402
import live_bot as lb          # noqa: E402
import paper_bot as pb         # noqa: E402
from risk_bot import size_for  # noqa: E402

BARS_15M = int(os.environ.get("COMBO_BARS", 8640))     # ~90 يوم
FEE_RATE = 0.001
RISK = 1.0
MAX_NOTIONAL = 500.0
RR = 1.5
OUT = os.path.join(HERE, "data", "combo_backtest.txt")


def signals(df):
    cfg = fb.Config(fee_bps=pb.FEE_BPS, max_hold=lb.MAX_HOLD)
    sigs = cb.collect_signals(df, cfg)
    cb.tag_signals(df, sigs, pb.FEE_BPS)
    a3.tag_trend(df, sigs)
    out = []
    for t, s in sorted(sigs.items()):
        if "tags" not in s or s["side"] != "long" or not (s["tags"]["trend"] and s["tags"]["support"]):
            continue
        ref = float(df["close"].iloc[t])
        if s["stop"] < ref < s["target"]:
            out.append(dict(t=t, entry=ref, stop=float(s["stop"]), target=float(s["target"])))
    return out


def cloud_ok_series(df15, df1h):
    """لكل شمعة 15 دقيقة: هل آخر شمعة ساعة مكتملة (عند إغلاق شمعة الـ15) أغلقت فوق السحابة؟"""
    ich = ib.ichimoku(df1h)
    top = np.maximum(ich["span_a"].to_numpy(), ich["span_b"].to_numpy())
    above = df1h["close"].to_numpy() > top            # NaN يعطي False
    close_1h = (df1h.index + pd.Timedelta(hours=1)).to_numpy()
    close_15 = (df15.index + pd.Timedelta(minutes=15)).to_numpy()
    k = np.searchsorted(close_1h, close_15, side="right") - 1
    res = np.zeros(len(df15), dtype=bool)
    ok = k >= 0
    res[ok] = above[k[ok]]
    return res


def simulate(df, s):
    lo, hi, cl = df["low"].to_numpy(), df["high"].to_numpy(), df["close"].to_numpy()
    for i in range(s["t"] + 1, len(df)):
        if lo[i] <= s["stop"]:
            return "stop", s["stop"], i
        if hi[i] >= s["target"]:
            return "target", s["target"], i
        if i - s["t"] >= lb.MAX_HOLD:
            return "timeout", float(cl[i]), i
    return None, None, None


def run_variant(df, sigs, cloud, name):
    rows, busy = [], -1
    for s in sigs:
        s = dict(s)
        if s["t"] <= busy:
            continue
        r = (s["target"] - s["entry"]) / (s["entry"] - s["stop"])
        if name in "BDE" and not cloud[s["t"]]:
            continue
        if name in "CD" and r < RR:
            continue
        if name in "EF" and r < RR:
            s["target"] = s["entry"] + RR * (s["entry"] - s["stop"])
        reason, px, j = simulate(df, s)
        if reason is None:
            continue
        q = size_for(s["entry"], s["stop"], RISK, MAX_NOTIONAL)
        gross = (px - s["entry"]) * q
        fees = (s["entry"] + px) * q * FEE_RATE
        rows.append(dict(time=df.index[s["t"]], reason=reason, gross=gross, fees=fees, pnl=gross - fees,
                         rr=(s["target"] - s["entry"]) / (s["entry"] - s["stop"])))
        busy = j
    return rows


def stats(t):
    if t.empty:
        return "لا صفقات"
    w, l = t[t.pnl > 0], t[t.pnl <= 0]
    pf = w.pnl.sum() / -l.pnl.sum() if l.pnl.sum() < 0 else float("inf")
    return (f"صفقات={len(t)} | نجاح={len(w) / len(t):.0%} | صافي={t.pnl.sum():+.2f}$ (متوسط {t.pnl.mean():+.3f}R)"
            f" | PF={pf:.2f} | قبل الرسوم={t.gross.sum():+.2f}$ | رسوم={t.fees.sum():.2f}$ | متوسط الهدف={t.rr.mean():.2f}R")


def main():
    names = {"A": "الفيصل كما هو", "B": "الفيصل + سحابة الساعة", "C": "الفيصل + تخطي الهدف < 1.5R",
             "D": "سحابة الساعة + تخطي الهدف < 1.5R", "E": "سحابة الساعة + إبعاد الهدف لـ 1.5R",
             "F": "الفيصل + إبعاد الهدف لـ 1.5R"}
    allrows = {k: [] for k in names}
    persym = {k: {} for k in names}
    for sym in pb.SYMBOLS:
        try:
            df = fb.load_ccxt(pb.EXCHANGE, sym, pb.TF, BARS_15M)
            d1 = fb.load_ccxt(pb.EXCHANGE, sym, "1h", BARS_15M // 4 + 200)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
            continue
        sigs = signals(df)
        cloud = cloud_ok_series(df, d1)
        print(f"{sym}: {len(sigs)} إشارة ts شراء")
        for k in names:
            rows = run_variant(df, sigs, cloud, k)
            allrows[k] += rows
            persym[k][sym] = sum(r["pnl"] for r in rows)
    days = BARS_15M // 96
    lines = [f"اختبار تاريخي لدمج الفيصل + سحابة الساعة + إصلاح الهدف (شراء فقط، 15 دقيقة، آخر ~{days} يوم، 20 عملة)",
             "خسارة 1$ عند الستوب، رسوم 0.1% لكل جهة، صفقة وحدة لكل عملة.", ""]
    for k, label in names.items():
        t = pd.DataFrame(allrows[k])
        lines.append(f"== {k}) {label}")
        lines.append("الكل: " + stats(t))
        if not t.empty:
            t = t.sort_values("time")
            m = len(t) // 2
            lines.append("النص الأول: " + stats(t.iloc[:m]))
            lines.append("النص الثاني: " + stats(t.iloc[m:]))
            ps = pd.Series(persym[k])
            lines.append(f"عملات رابحة: {(ps > 0).sum()}/{len(ps)} | أسباب الخروج: {t.reason.value_counts().to_dict()}")
        lines.append("")
    txt = "\n".join(lines)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
