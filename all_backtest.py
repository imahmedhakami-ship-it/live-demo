#!/usr/bin/env python3
"""
all_backtest.py - اختبار تاريخي لدمج كل الاستراتيجيات مع بعض (شراء فقط، فريم 15 دقيقة، آخر ~90 يوم، 20 عملة).

الاستراتيجيات الأساسية (السبع بوتات مبنية على هذي الأربع + طرق إدارة وفلاتر):
  FAISAL   إشارات الفيصل ts (البوتات: live/risk/partial/cloud)
  ICHI     تقاطع إيشيموكو (ichimoku_bot)
  SWEEP    سحب سيولة أدنى أمس + شمعة رفض (sweep_bot)
  FIB      كسر هيكل + فيبوناتشي 0.70-0.78 بأقل ستوب 1% (fib_bot، هنا على 15 دقيقة)
طرق الدمج:
  1) كل استراتيجية لحالها (مرجع).
  2) "توافق": نأخذ إشارة الاستراتيجية فقط إذا أعطت استراتيجية ثانية (غيرها) إشارة شراء على نفس العملة خلال آخر 8 شموع (ساعتين).
     الصفقة تأخذ ستوب وهدف الاستراتيجية اللي دخلت.
  3) كل الإشارات المتوافقة مع بعض في محفظة وحدة (صفقة وحدة لكل عملة).
  4) نفس 3 + فلتر سحابة الساعة.
  5) نفس 3 لكن بإدارة قفل النص عند 1R ونقل الستوب للدخول (مثل partial_bot).
خسارة 1$ عند الستوب، رسوم 0.1% لكل جهة، حد 500$، الستوب أولًا إذا لمست الشمعة الاثنين، خروج بعد 100 شمعة.
يكتب data/all_backtest.txt. لا يغيّر أي بوت.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combo_backtest as cbt   # noqa: E402
import faisal_bot as fb        # noqa: E402
import fib_bot as fbb          # noqa: E402
import ichimoku_bot as ib      # noqa: E402
import paper_bot as pb         # noqa: E402
import sweep_bot as sb         # noqa: E402
from risk_bot import size_for  # noqa: E402

BARS = int(os.environ.get("ALL_BARS", 8640))
WINDOW = 8
MAX_HOLD = 100
FEE_RATE, RISK, MAX_NOTIONAL = 0.001, 1.0, 500.0
OUT = os.path.join(HERE, "data", "all_backtest.txt")
STRATS = ["FAISAL", "ICHI", "SWEEP", "FIB"]
LABEL = {"FAISAL": "الفيصل", "ICHI": "إيشيموكو", "SWEEP": "سحب السيولة", "FIB": "فيبوناتشي"}


def all_signals(df):
    sig = []
    for s in cbt.signals(df):
        sig.append(dict(strat="FAISAL", t=s["t"], start=s["t"] + 1, entry=s["entry"], stop=s["stop"], target=s["target"]))
    ib.FRESH_BARS = 10 ** 9
    c = df["close"].to_numpy()
    for s in ib.signals(df, ""):
        t = df.index.get_loc(pd.Timestamp(s["signal_time"]))
        entry, stop = float(c[t]), s["stop"]
        d = (entry - stop) / entry
        if ib.MIN_STOP <= d <= ib.MAX_STOP:
            sig.append(dict(strat="ICHI", t=t, start=t + 1, entry=entry, stop=stop, target=entry + ib.R_TARGET * (entry - stop)))
    for s in sb.find_setups(df):
        sig.append(dict(strat="SWEEP", t=s["entry_i"], start=s["entry_i"], entry=s["entry"], stop=s["stop"], target=s["target"]))
    fbb.MIN_STOP = 0.01
    for s in fbb.find_setups(df):
        sig.append(dict(strat="FIB", t=s["entry_i"], start=s["entry_i"] + 1, entry=s["entry"], stop=s["stop"], target=s["target"]))
    return sorted(sig, key=lambda x: x["t"])


def confirmed(sig):
    times = {k: np.array([s["t"] for s in sig if s["strat"] == k]) for k in STRATS}
    out = []
    for s in sig:
        n = 0
        for k in STRATS:
            if k == s["strat"] or len(times[k]) == 0:
                continue
            tk = times[k]
            if ((tk <= s["t"]) & (tk >= s["t"] - WINDOW)).any():
                n += 1
        if n >= 1:
            out.append(dict(s, others=n))
    return out


def simulate(df, s, partial=False):
    lo, hi, cl = df["low"].to_numpy(), df["high"].to_numpy(), df["close"].to_numpy()
    e, stop, tgt = s["entry"], s["stop"], s["target"]
    r = e - stop
    pp = e + r if e + r < tgt else e + (tgt - e) / 2
    done = False
    for i in range(s["start"], len(df)):
        if lo[i] <= stop:
            return ("be" if done else "stop"), stop, i, done, pp
        if partial and not done and hi[i] >= pp:
            done, stop = True, e
            if hi[i] >= tgt:
                return "target", tgt, i, done, pp
            continue
        if hi[i] >= tgt:
            return "target", tgt, i, done, pp
        if i - s["t"] >= MAX_HOLD:
            return "timeout", float(cl[i]), i, done, pp
    return None, None, None, done, pp


def trade_rows(df, sigs, partial=False, cloud=None):
    rows, busy = [], -1
    for s in sigs:
        if s["t"] <= busy or (cloud is not None and not cloud[s["t"]]):
            continue
        reason, px, j, done, pp = simulate(df, s, partial)
        if reason is None:
            continue
        e = s["entry"]
        q = size_for(e, s["stop"], RISK, MAX_NOTIONAL)
        qp = q / 2 if done else 0.0
        gross = (pp - e) * qp + (px - e) * (q - qp)
        fees = (e * q + pp * qp + px * (q - qp)) * FEE_RATE
        rows.append(dict(time=df.index[s["t"]], strat=s["strat"], reason=reason, gross=gross, fees=fees, pnl=gross - fees))
        busy = j
    return rows


def stats(t):
    if t.empty:
        return "لا صفقات"
    w, l = t[t.pnl > 0], t[t.pnl <= 0]
    pf = w.pnl.sum() / -l.pnl.sum() if l.pnl.sum() < 0 else float("inf")
    return (f"صفقات={len(t)} | نجاح={len(w) / len(t):.0%} | صافي={t.pnl.sum():+.2f}$ (متوسط {t.pnl.mean():+.3f}R)"
            f" | PF={pf:.2f} | قبل الرسوم={t.gross.sum():+.2f}$ | رسوم={t.fees.sum():.2f}$")


def main():
    res = {f"alone_{k}": [] for k in STRATS}
    res.update({f"conf_{k}": [] for k in STRATS})
    res.update(pool=[], pool_cloud=[], pool_partial=[])
    nsig = {k: 0 for k in STRATS}
    for sym in pb.SYMBOLS:
        try:
            df = fb.load_ccxt(pb.EXCHANGE, sym, pb.TF, BARS)
            d1 = fb.load_ccxt(pb.EXCHANGE, sym, "1h", BARS // 4 + 200)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
            continue
        sig = all_signals(df)
        conf = confirmed(sig)
        cloud = cbt.cloud_ok_series(df, d1)
        for k in STRATS:
            mine = [s for s in sig if s["strat"] == k]
            nsig[k] += len(mine)
            res[f"alone_{k}"] += trade_rows(df, mine)
            res[f"conf_{k}"] += trade_rows(df, [s for s in conf if s["strat"] == k])
        res["pool"] += trade_rows(df, conf)
        res["pool_cloud"] += trade_rows(df, conf, cloud=cloud)
        res["pool_partial"] += trade_rows(df, conf, partial=True)
        print(sym, {k: sum(1 for s in sig if s["strat"] == k) for k in STRATS}, "متوافقة:", len(conf))
    days = BARS // 96
    L = [f"اختبار تاريخي لدمج كل الاستراتيجيات (شراء فقط، 15 دقيقة، آخر ~{days} يوم، 20 عملة)",
         "خسارة 1$ عند الستوب، رسوم 0.1% لكل جهة، صفقة وحدة لكل عملة. التوافق = استراتيجية ثانية أعطت إشارة خلال آخر ساعتين.",
         f"عدد الإشارات: " + ", ".join(f"{LABEL[k]} {nsig[k]}" for k in STRATS), ""]
    L.append("== 1) كل استراتيجية لحالها")
    for k in STRATS:
        L.append(f"{LABEL[k]}: " + stats(pd.DataFrame(res[f'alone_{k}'])))
    L += ["", "== 2) كل استراتيجية بشرط التوافق مع استراتيجية ثانية"]
    for k in STRATS:
        L.append(f"{LABEL[k]}: " + stats(pd.DataFrame(res[f'conf_{k}'])))
    for key, label in (("pool", "3) كل الإشارات المتوافقة في محفظة وحدة"),
                       ("pool_cloud", "4) نفس 3 + فلتر سحابة الساعة"),
                       ("pool_partial", "5) نفس 3 + قفل النص عند 1R ونقل الستوب للدخول")):
        t = pd.DataFrame(res[key])
        L += ["", f"== {label}", "الكل: " + stats(t)]
        if not t.empty:
            t = t.sort_values("time")
            m = len(t) // 2
            L.append("النص الأول: " + stats(t.iloc[:m]))
            L.append("النص الثاني: " + stats(t.iloc[m:]))
            L.append("حسب الاستراتيجية اللي دخلت: " + ", ".join(
                f"{LABEL[k]} {len(g)} صفقة {g.pnl.sum():+.2f}$" for k, g in t.groupby("strat")))
    txt = "\n".join(L)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
