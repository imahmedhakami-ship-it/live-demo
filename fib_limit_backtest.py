#!/usr/bin/env python3
"""
fib_limit_backtest.py - اختبار تاريخي لاستراتيجية الفيبوناتشي (كسر هيكل + منطقة 0.70-0.78) بأوامر Limit بدل Market.

الفرق عن fib_bot:
  - بدل انتظار شمعة خضراء والدخول Market، نحط أمر شراء Limit داخل المنطقة أول ما يصير كسر الهيكل،
    ونحدّث سعره مع ارتفاع القمة، لين يلمسه السعر.
  - التنفيذ: فقط إذا نزل السعر تحت سعر الأمر (مو مجرد لمسه)، عشان نحسب إن فيه ناس قبلنا في الطابور.
  - الهدف أمر Limit (رسوم Maker)، والستوب Market (رسوم Taker).
  - شمعة التنفيذ: إذا وصلت للستوب نفس الشمعة نحسبها خسارة، والهدف ما نحسبه إلا من الشمعة اللي بعدها (متحفظ).
النسخ: الفريم (5m، 15m) × سعر الأمر (0.70 أو 0.74) × أقل ستوب (0.15% أو 1%).
الرسوم: ثلاث حالات: OKX العادي (Maker 0.08% / Taker 0.10%)، مستوى VIP تقريبي (0.02% / 0.05%)، ومقارنة بالـ Market الكامل (0.10% / 0.10%).
خسارة 1$ عند الستوب، حد 500$، صفقة وحدة لكل عملة. يكتب data/fib_limit_backtest.txt. لا يغيّر أي بوت.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import faisal_bot as fb        # noqa: E402
import paper_bot as pb         # noqa: E402
from risk_bot import size_for  # noqa: E402

PIVOT, EMA_LEN = 3, 50
ZONE_TOP, STOP_LVL, R_TARGET = 0.70, 0.85, 2.0
EXPIRY, MAX_HOLD = 150, 150
RISK, MAX_NOTIONAL = 1.0, 500.0
FEES = {"OKX عادي (Maker 0.08% / Taker 0.10%)": (0.0008, 0.0010),
        "VIP تقريبي (Maker 0.02% / Taker 0.05%)": (0.0002, 0.0005),
        "مقارنة: كله Market (0.10% / 0.10%)": (0.0010, 0.0010)}
BARS = {"5m": 8640, "15m": 8640}          # 5m ~30 يوم، 15m ~90 يوم
OUT = os.path.join(HERE, "data", "fib_limit_backtest.txt")


def trades(df, entry_lvl, min_stop):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    ema = df["close"].ewm(span=EMA_LEN, adjust=False).mean().to_numpy()
    n = len(df)
    out = []
    last_ph, ph_idx, ph_broken = None, None, True
    act, i = None, 0
    while i < n:
        j = i - PIVOT
        if j >= PIVOT and h[j] == h[j - PIVOT:j + PIVOT + 1].max():
            last_ph, ph_idx, ph_broken = h[j], j, False
        bos = last_ph is not None and not ph_broken and c[i] > last_ph and c[i] > ema[i] and i > EMA_LEN
        if bos:
            ph_broken = True
            act = dict(lo=l[ph_idx:i + 1].min(), hi=h[i], start=i)
            i += 1
            continue
        if act is not None:
            if i - act["start"] > EXPIRY:
                act = None
            else:
                hi, lo = act["hi"], act["lo"]
                rng = hi - lo
                limit, stop = hi - entry_lvl * rng, hi - STOP_LVL * rng
                if rng > 0 and (limit - stop) / limit >= min_stop and l[i] < limit:
                    entry = min(limit, o[i])                 # إذا فتحت الشمعة تحت الأمر يتنفذ بالافتتاح
                    target = limit + R_TARGET * (limit - stop)
                    reason, px, k = None, None, None
                    if l[i] <= stop:
                        reason, px, k = "stop", stop, i
                    else:
                        for m in range(i + 1, n):
                            if l[m] <= stop:
                                reason, px, k = "stop", stop, m
                                break
                            if h[m] >= target:
                                reason, px, k = "target", target, m
                                break
                            if m - i >= MAX_HOLD:
                                reason, px, k = "timeout", float(c[m]), m
                                break
                    if reason is None:
                        break
                    out.append(dict(time=df.index[i], entry=entry, stop=stop, px=px, reason=reason))
                    act, i = None, k + 1                     # صفقة وحدة لكل عملة
                    continue
                if rng > 0 and l[i] >= limit:
                    act["hi"] = max(hi, h[i])                # القمة تتحدث لين يتنفذ الأمر
        i += 1
    return out


def pnl_rows(tr, maker, taker):
    rows = []
    for t in tr:
        q = size_for(t["entry"], t["stop"], RISK, MAX_NOTIONAL)
        gross = (t["px"] - t["entry"]) * q
        exit_fee = maker if t["reason"] == "target" else taker
        fees = t["entry"] * q * maker + t["px"] * q * exit_fee
        rows.append(dict(time=t["time"], reason=t["reason"], gross=gross, fees=fees, pnl=gross - fees))
    return pd.DataFrame(rows)


def stats(t):
    if t.empty:
        return "لا صفقات"
    w, l = t[t.pnl > 0], t[t.pnl <= 0]
    pf = w.pnl.sum() / -l.pnl.sum() if l.pnl.sum() < 0 else float("inf")
    return (f"صفقات={len(t)} | نجاح={len(w) / len(t):.0%} | صافي={t.pnl.sum():+.2f}$ (متوسط {t.pnl.mean():+.3f}R)"
            f" | PF={pf:.2f} | قبل الرسوم={t.gross.sum():+.2f}$ | رسوم={t.fees.sum():.2f}$")


def main():
    data = {}
    for tf, bars in BARS.items():
        for sym in pb.SYMBOLS:
            try:
                data[(tf, sym)] = fb.load_ccxt(pb.EXCHANGE, sym, tf, bars)
            except Exception as e:
                print(f"تخطي {sym} {tf}: {str(e)[:80]}")
    L = ["اختبار تاريخي: الفيبوناتشي بأوامر Limit (شراء فقط، 20 عملة، هدف 2R، ستوب عند 0.85)",
         "الدخول Limit داخل المنطقة بدون انتظار شمعة تأكيد. 5m = آخر ~30 يوم، 15m = آخر ~90 يوم.", ""]
    for tf in BARS:
        for lvl in (0.70, 0.74):
            for ms in (0.0015, 0.01):
                tr = []
                for (t2, sym), df in data.items():
                    if t2 == tf:
                        tr += trades(df, lvl, ms)
                L.append(f"== فريم {tf} | سعر الأمر عند {lvl} | أقل ستوب {ms:.2%}")
                if not tr:
                    L += ["لا صفقات", ""]
                    continue
                for name, (mk, tk) in FEES.items():
                    L.append(f"{name}: " + stats(pnl_rows(tr, mk, tk)))
                t = pnl_rows(tr, *FEES["OKX عادي (Maker 0.08% / Taker 0.10%)"]).sort_values("time")
                m = len(t) // 2
                L.append(f"  النص الأول (OKX عادي): {stats(t.iloc[:m])}")
                L.append(f"  النص الثاني (OKX عادي): {stats(t.iloc[m:])}")
                L.append("")
                print("\n".join(L[-7:]))
    txt = "\n".join(L)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
