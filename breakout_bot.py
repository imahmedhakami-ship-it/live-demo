#!/usr/bin/env python3
"""
breakout_bot.py - استراتيجية "الاختراق ثم إعادة الاختبار" (شراء فقط).

الفكرة (من الفيديو):
  1) اتجاه صاعد واضح.
  2) السعر يخترق مقاومة (قمة سابقة).
  3) ينتظر تصحيح السعر لمنطقة الاختراق (المقاومة تصير دعم).
  4) التأكيد: شمعة انعكاس صاعدة عند الدعم.
  5) إدارة المخاطر: الربح أكبر من الخسارة.

القواعد بالأرقام (مثبتة، لا تُعدَّل أثناء التجربة):
  - الاتجاه الصاعد: الإغلاق فوق متوسط 50 شمعة، ومتوسط 50 فوق متوسط 200.
  - المقاومة: أعلى سعر في آخر 50 شمعة. الاختراق: إغلاق فوقها بشرط الاتجاه الصاعد.
  - منطقة الاختراق (الدعم الجديد): مستوى المقاومة ± نص ATR(14).
  - إعادة الاختبار: خلال 20 شمعة بعد الاختراق ينزل السعر لأعلى المنطقة.
    يُلغى الإعداد إذا أغلق السعر تحت المستوى بأكثر من 1 ATR (اختراق كاذب) أو مرت 20 شمعة.
  - التأكيد: شمعة خضراء تلمس المنطقة وتغلق فوق مستوى الاختراق، ويكون ذيلها السفلي أكبر من جسمها أو تبتلع جسم الشمعة اللي قبلها.
  - الدخول: افتتاح الشمعة اللي بعد التأكيد. الستوب: أدنى سعر في إعادة الاختبار ناقص ربع ATR.
  - الهدف: 3 أضعاف المخاطرة (الاختبار يقارن 2R و3R، و3R كان الأفضل). خروج بعد 60 شمعة.
  - التشغيل الورقي على كريبتو فريم الساعة (الأفضل في الاختبار التاريخي).
  - صفقة وحدة لكل رمز. خسارة 1$ عند الستوب، حد 500$ للصفقة.
  - الستوب أولًا إذا لمست الشمعة الستوب والهدف معًا (متحفظ).

ورقي بالكامل: بلا مفاتيح وبلا أوامر.

الاستخدام:
  python breakout_bot.py --backtest   (كريبتو يومي و4 ساعات و1 ساعة + أسهم سعودية يومي، يكتب data/breakout_backtest.txt)
  python breakout_bot.py --once       (التشغيل الورقي على الكريبتو بالفريم المعتمد LIVE_TF)
  python breakout_bot.py --summary
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import faisal_bot as fb        # noqa: E402
import paper_bot as pb         # noqa: E402
from risk_bot import size_for  # noqa: E402

DATA = os.path.join(HERE, "data")
STATE = os.path.join(DATA, "breakout_state.json")
TRADES = os.path.join(DATA, "breakout_trades.csv")
BACKTEST = os.path.join(DATA, "breakout_backtest.txt")
KILL = os.path.join(HERE, "KILL_BREAKOUT")
LOOKBACK, RETEST_BARS, MAX_HOLD = 50, 20, 60
ZONE_ATR, FAIL_ATR, STOP_ATR = 0.5, 1.0, 0.25
R_TARGET = 3.0          # 3R: أفضل نسخة في الاختبار التاريخي (كريبتو ساعة)
RISK, MAX_NOTIONAL = 1.0, 500.0
CRYPTO_FEE, SAUDI_FEE = 0.001, 0.0015
LIVE_TF, LIVE_BARS = "1h", 600   # فريم الساعة: الوحيد الرابح للكريبتو في الاختبار
SAUDI = ["2222.SR", "1120.SR", "2010.SR", "7010.SR", "1180.SR", "2082.SR", "1150.SR", "1211.SR", "2280.SR",
         "4190.SR", "1010.SR", "2020.SR", "4013.SR", "2350.SR", "4200.SR", "1060.SR", "4030.SR", "2310.SR",
         "4001.SR", "1050.SR"]


def utcnow():
    return pd.Timestamp.now("UTC").tz_localize(None).floor("s")


def atr(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def find_setups(df, r_target=R_TARGET):
    """كل إعدادات الدخول: entry_i = شمعة الدخول (افتتاحها)."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    s50 = df["close"].rolling(50).mean().to_numpy()
    s200 = df["close"].rolling(200).mean().to_numpy()
    a = atr(df).to_numpy()
    res = df["high"].rolling(LOOKBACK).max().shift(1).to_numpy()
    out, act = [], None
    for i in range(201, len(df) - 1):
        if act is not None:
            lvl, A = act["lvl"], act["atr"]
            if i - act["b"] > RETEST_BARS or c[i] < lvl - FAIL_ATR * A:
                act = None
            else:
                zone_top = lvl + ZONE_ATR * A
                if l[i] <= zone_top:
                    act["touched"] = True
                    act["low"] = min(act["low"], l[i])
                if act["touched"]:
                    body = abs(c[i] - o[i])
                    lower = min(o[i], c[i]) - l[i]
                    engulf = c[i] > o[i - 1] and o[i] <= c[i - 1] and c[i - 1] < o[i - 1]
                    if c[i] > o[i] and c[i] > lvl and l[i] <= zone_top and (lower > body or engulf):
                        entry = o[i + 1]
                        stop = act["low"] - STOP_ATR * A
                        if stop < entry:
                            out.append(dict(entry_i=i + 1, entry=float(entry), stop=float(stop),
                                            target=float(entry + r_target * (entry - stop)),
                                            level=float(lvl), breakout_time=str(df.index[act["b"]]),
                                            confirm_time=str(df.index[i])))
                        act = None
                        continue
        if act is None and not np.isnan(res[i]) and not np.isnan(s200[i]) and not np.isnan(a[i]):
            if c[i] > res[i] and c[i] > s50[i] > s200[i] and c[i - 1] <= res[i]:
                act = dict(b=i, lvl=res[i], atr=a[i], touched=False, low=np.inf)
    return out


def simulate(df, s):
    lo, hi, cl = df["low"].to_numpy(), df["high"].to_numpy(), df["close"].to_numpy()
    for i in range(s["entry_i"], len(df)):
        if lo[i] <= s["stop"]:
            return "stop", s["stop"], i
        if hi[i] >= s["target"]:
            return "target", s["target"], i
        if i - s["entry_i"] + 1 >= MAX_HOLD:
            return "timeout", float(cl[i]), i
    return None, None, None


def pnl_of(entry, stop, px, fee):
    q = size_for(entry, stop, RISK, MAX_NOTIONAL)
    gross = (px - entry) * q
    fees = (entry + px) * q * fee
    return q, gross, fees, gross - fees


# ---------------- الاختبار التاريخي ----------------
def bt_rows(df, fee, r_target):
    rows, busy = [], -1
    for s in find_setups(df, r_target):
        if s["entry_i"] <= busy:
            continue
        reason, px, j = simulate(df, s)
        if reason is None:
            continue
        q, gross, fees, pnl = pnl_of(s["entry"], s["stop"], px, fee)
        rows.append(dict(time=df.index[s["entry_i"]], reason=reason, gross=gross, fees=fees, pnl=pnl,
                         stop_pct=(s["entry"] - s["stop"]) / s["entry"], bars=j - s["entry_i"] + 1))
        busy = j
    return rows


def stats(t):
    if t.empty:
        return "لا صفقات"
    w, l = t[t.pnl > 0], t[t.pnl <= 0]
    pf = w.pnl.sum() / -l.pnl.sum() if l.pnl.sum() < 0 else float("inf")
    return (f"صفقات={len(t)} | نجاح={len(w) / len(t):.0%} | صافي={t.pnl.sum():+.2f}$ (متوسط {t.pnl.mean():+.3f}R)"
            f" | PF={pf:.2f} | قبل الرسوم={t.gross.sum():+.2f}$ | رسوم={t.fees.sum():.2f}$")


def backtest(args):
    groups = []
    for tf, bars, label in (("1d", 1500, "كريبتو يومي (~4 سنوات)"), ("4h", 3000, "كريبتو 4 ساعات (~16 شهر)"),
                            ("1h", 6000, "كريبتو ساعة (~8 شهور)")):
        dfs = {}
        for sym in pb.SYMBOLS:
            try:
                dfs[sym] = fb.load_ccxt(pb.EXCHANGE, sym, tf, bars)
            except Exception as e:
                print(f"تخطي {sym} {tf}: {str(e)[:80]}")
        groups.append((label, dfs, CRYPTO_FEE))
    dfs = {}
    for sym in SAUDI:
        try:
            d = fb.load_yf(sym, "1d", "10y")
            if len(d) > 300:
                dfs[sym] = d
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
    groups.append(("أسهم سعودية يومي (~10 سنوات، 20 سهم كبير)", dfs, SAUDI_FEE))
    L = ["اختبار تاريخي: الاختراق ثم إعادة الاختبار + شمعة انعكاس (شراء فقط)",
         "خسارة 1$ عند الستوب، رسوم 0.1% لكل جهة للكريبتو و0.15% للأسهم السعودية، صفقة وحدة لكل رمز.", ""]
    for label, dfs, fee in groups:
        L.append(f"== {label} | رموز: {len(dfs)}")
        for rt in (2.0, 3.0):
            rows = []
            persym = {}
            for sym, df in dfs.items():
                r = bt_rows(df, fee, rt)
                rows += r
                persym[sym] = sum(x["pnl"] for x in r)
            t = pd.DataFrame(rows)
            L.append(f"هدف {rt:.0f}R: " + stats(t))
            if not t.empty:
                t = t.sort_values("time")
                m = len(t) // 2
                ps = pd.Series(persym)
                L.append(f"   النص الأول: {stats(t.iloc[:m])}")
                L.append(f"   النص الثاني: {stats(t.iloc[m:])}")
                L.append(f"   رموز رابحة: {(ps > 0).sum()}/{len(ps)} | متوسط الستوب: {t.stop_pct.mean():.2%}"
                         f" | متوسط المدة: {t.bars.mean():.0f} شمعة | أسباب الخروج: {t.reason.value_counts().to_dict()}")
        L.append("")
        print("\n".join(L[-8:]))
    txt = "\n".join(L)
    os.makedirs(DATA, exist_ok=True)
    open(BACKTEST, "w").write(txt + "\n")
    print(txt)


# ---------------- التشغيل الورقي ----------------
def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return dict(start=str(utcnow()), open={}, seen=[], total_pnl=0.0, trades=0)


def save_state(st):
    os.makedirs(DATA, exist_ok=True)
    json.dump(st, open(STATE, "w"), ensure_ascii=False, indent=1)


def log_trade(row):
    os.makedirs(DATA, exist_ok=True)
    df = pd.DataFrame([row])
    if os.path.exists(TRADES):
        df = pd.concat([pd.read_csv(TRADES), df], ignore_index=True)
    df.to_csv(TRADES, index=False)


def close_trade(st, sym, p, reason, px, t):
    q, gross, fees, pnl = pnl_of(p["entry"], p["stop"], px, CRYPTO_FEE)
    st["total_pnl"] += pnl
    st["trades"] += 1
    log_trade(dict(symbol=sym, breakout_time=p["breakout_time"], entry_bar=p["entry_bar"], entry=p["entry"],
                   stop=p["stop"], target=p["target"], exit_bar=t, exit=px, qty=q, notional=round(p["entry"] * q, 2),
                   gross_usd=round(gross, 4), fees_usd=round(fees, 4), pnl_usd=round(pnl, 4), reason=reason))
    print(f"أُغلق {sym} ({reason}) | صافي {pnl:+.4f}$ | الكلي {st['total_pnl']:+.2f}$ بعد {st['trades']} صفقة")


def cycle(args):
    if os.path.exists(KILL):
        print("ملف KILL_BREAKOUT موجود: التوقف.")
        return
    st = load_state()
    start = pd.Timestamp(st["start"])
    for sym in pb.SYMBOLS:
        try:
            df = fb.load_ccxt(pb.EXCHANGE, sym, LIVE_TF, LIVE_BARS)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
            continue
        p = st["open"].get(sym)
        free_from = start
        if p:
            idx = int(np.searchsorted(df.index.values, np.datetime64(pd.Timestamp(p["entry_bar"]))))
            reason, px, j = simulate(df, dict(entry_i=idx, stop=p["stop"], target=p["target"]))
            if reason is None:
                continue
            close_trade(st, sym, p, reason, px, str(df.index[j]))
            del st["open"][sym]
            free_from = df.index[j]
        for s in find_setups(df):
            t = df.index[s["entry_i"]]
            key = f"{sym}|{t}"
            if t <= free_from or key in st["seen"]:
                continue
            st["seen"] = (st["seen"] + [key])[-2000:]
            p = dict(entry_bar=str(t), entry=s["entry"], stop=s["stop"], target=s["target"], breakout_time=s["breakout_time"])
            reason, px, j = simulate(df, s)
            if reason is None:
                st["open"][sym] = p
                print(f"دخول ورقي {sym} {t} بسعر {s['entry']:.6g} | ستوب {s['stop']:.6g} | هدف {s['target']:.6g}")
                break
            close_trade(st, sym, p, reason, px, str(df.index[j]))
            free_from = df.index[j]
    print(f"صفقات مفتوحة: {len(st['open'])}")
    save_state(st)


def summary():
    if not os.path.exists(TRADES):
        print("لا صفقات مغلقة بعد.")
        return
    t = pd.read_csv(TRADES).rename(columns={"pnl_usd": "pnl", "gross_usd": "gross", "fees_usd": "fees"})
    print(stats(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        return summary()
    if args.backtest:
        return backtest(args)
    if not args.once:
        ap.error("حدد --once أو --backtest أو --summary")
    cycle(args)


if __name__ == "__main__":
    main()
