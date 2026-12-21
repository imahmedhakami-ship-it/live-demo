#!/usr/bin/env python3
"""
ichimoku_bot.py - بوت ورقي ثالث مستقل: استراتيجية الإيشيموكو، شراء فقط، إطار 15 دقيقة، بيانات OKX الحقيقية.
نفس أساس المقارنة مع risk_bot: الخسارة عند الوقف = 1 دولار، ورسوم 0.1% لكل جهة، ومركز واحد فقط.
ورقي بالكامل: بلا مفاتيح وبلا أوامر. لا يلمس ملفات البوتين الآخرين.

القواعد (مثبتة، لا تُعدَّل أثناء التجربة):
  الإعدادات: تنكن 9، كيجن 26، سبان B 52، الإزاحة 26.
  دخول شراء عند إغلاق شمعة فيها كل الشروط:
    1) تقاطع التنكن فوق الكيجن في هذه الشمعة (كان تحته أو يساويه في الشمعة السابقة).
    2) الإغلاق فوق السحابة (فوق أعلى سبان A وسبان B الحاليين).
    3) السحابة القادمة صاعدة (سبان A المحسوب الآن > سبان B المحسوب الآن).
    4) الشيكو: الإغلاق الحالي أعلى من إغلاق قبل 26 شمعة.
  الوقف: الكيجن عند الإشارة. يُتخطى إذا كان الوقف أقرب من 0.3% أو أبعد من 5% من السعر.
  الهدف: 2R (ضعف المسافة بين الدخول والوقف).
  الخروج: الوقف أو الهدف إذا لمسته شمعة (الوقف أولًا إذا لمس الاثنين)، أو بآخر إغلاق بعد 100 شمعة.

الاستخدام:
  python ichimoku_bot.py --once          (من GitHub Actions كل 15 دقيقة)
  python ichimoku_bot.py --summary       (ملخص النتائج)
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import faisal_bot as fb        # noqa: E402
import paper_bot as pb         # noqa: E402
from risk_bot import size_for  # noqa: E402

DATA = os.path.join(HERE, "data")
STATE = os.path.join(DATA, "ichimoku_state.json")
TRADES = os.path.join(DATA, "ichimoku_trades.csv")
KILL = os.path.join(HERE, "KILL_ICHIMOKU")
RISK_USD = 1.0
MAX_NOTIONAL = 500.0
FEE_RATE = 0.001
TENKAN, KIJUN, SPAN_B, SHIFT = 9, 26, 52, 26
R_TARGET = 2.0
MIN_STOP, MAX_STOP = 0.003, 0.05
MAX_HOLD = 100
FRESH_BARS = 2
BARS = 300


def utcnow():
    return pd.Timestamp.now("UTC").tz_localize(None).floor("s")


def get_df(sym, args):
    if args.demo:
        return pb.demo_df(abs(hash(sym)) % 1000 + 1).iloc[-BARS:]
    return fb.load_ccxt(pb.EXCHANGE, sym, pb.TF, BARS)


def ichimoku(df):
    h, l, c = df["high"], df["low"], df["close"]
    mid = lambda n: (h.rolling(n).max() + l.rolling(n).min()) / 2
    out = pd.DataFrame(index=df.index)
    out["tenkan"] = mid(TENKAN)
    out["kijun"] = mid(KIJUN)
    out["span_a_now"] = (out["tenkan"] + out["kijun"]) / 2       # السحابة القادمة (تُرسم بعد 26 شمعة)
    out["span_b_now"] = mid(SPAN_B)
    out["span_a"] = out["span_a_now"].shift(SHIFT)               # السحابة عند الشمعة الحالية
    out["span_b"] = out["span_b_now"].shift(SHIFT)
    out["chikou_ref"] = c.shift(SHIFT)
    return out


def signals(df, sym):
    ich = ichimoku(df)
    c = df["close"]
    out = []
    for t in range(max(len(df) - FRESH_BARS, 1), len(df)):
        i, p = ich.iloc[t], ich.iloc[t - 1]
        if i.isna().any() or p[["tenkan", "kijun"]].isna().any():
            continue
        cross = p["tenkan"] <= p["kijun"] and i["tenkan"] > i["kijun"]
        above = c.iloc[t] > max(i["span_a"], i["span_b"])
        bull_future = i["span_a_now"] > i["span_b_now"]
        chikou = c.iloc[t] > i["chikou_ref"]
        if cross and above and bull_future and chikou:
            out.append(dict(symbol=sym, signal_time=str(df.index[t]), ref=float(c.iloc[t]), stop=float(i["kijun"])))
    return out


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return dict(position=None, seen=[], total_pnl=0.0, trades=0)


def save_state(st):
    os.makedirs(DATA, exist_ok=True)
    json.dump(st, open(STATE, "w"), ensure_ascii=False, indent=1)


def log_trade(row):
    os.makedirs(DATA, exist_ok=True)
    df = pd.DataFrame([row])
    if os.path.exists(TRADES):
        df = pd.concat([pd.read_csv(TRADES), df], ignore_index=True)
    df.to_csv(TRADES, index=False)


def manage(st, args):
    p = st["position"]
    df = get_df(p["symbol"], args)
    bars = df[df.index > pd.Timestamp(p["entry_ref_time"])]
    reason, px = None, None
    for _, r in bars.iterrows():
        if r["low"] <= p["stop"]:
            reason, px = "stop", p["stop"]
            break
        if r["high"] >= p["target"]:
            reason, px = "target", p["target"]
            break
    if reason is None and len(bars) >= MAX_HOLD:
        reason, px = "timeout", float(df["close"].iloc[-1])
    if reason is None:
        print(f"مركز مفتوح: {p['symbol']} | شموع منذ الإشارة {len(bars)}")
        return
    q = p["qty"]
    gross = (px - p["entry"]) * q
    fees = (p["entry"] + px) * q * FEE_RATE
    pnl = gross - fees
    st["total_pnl"] += pnl
    st["trades"] += 1
    log_trade(dict(symbol=p["symbol"], signal_time=p["entry_ref_time"], entry_time=p["entry_time"], entry=p["entry"],
                   stop=p["stop"], target=p["target"], exit_time=str(utcnow()), exit=px, qty=q,
                   notional=round(p["entry"] * q, 2), gross_usd=round(gross, 4), fees_usd=round(fees, 4),
                   pnl_usd=round(pnl, 4), r_multiple=round(pnl / RISK_USD, 3), reason=reason))
    print(f"أُغلق {p['symbol']} ({reason}) | صافي {pnl:+.4f}$ | الكلي {st['total_pnl']:+.2f}$ بعد {st['trades']} صفقة")
    st["position"] = None


def cycle(args):
    if os.path.exists(KILL):
        print("ملف KILL_ICHIMOKU موجود: التوقف.")
        return
    st = load_state()
    if st["position"]:
        manage(st, args)
    if not st["position"]:
        cands, last_px = [], {}
        for sym in pb.SYMBOLS:
            try:
                df = get_df(sym, args)
                last_px[sym] = float(df["close"].iloc[-1])
                cands += signals(df, sym)
            except Exception as e:
                print(f"تخطي {sym}: {str(e)[:80]}")
        cands = [c for c in cands if f"{c['symbol']}|{c['signal_time']}" not in st["seen"]]
        if not cands:
            print("لا إشارة إيشيموكو جديدة الآن.")
        else:
            st["seen"] = (st["seen"] + [f"{x['symbol']}|{x['signal_time']}" for x in cands])[-500:]
            c = sorted(cands, key=lambda x: x["signal_time"])[-1]
            entry, stop = last_px[c["symbol"]], c["stop"]
            dist = (entry - stop) / entry
            if not (MIN_STOP <= dist <= MAX_STOP):
                print(f"تخطي {c['symbol']}: مسافة الوقف {dist:.2%} خارج المسموح")
            else:
                target = entry + R_TARGET * (entry - stop)
                qty = size_for(entry, stop, RISK_USD, MAX_NOTIONAL)
                st["position"] = dict(symbol=c["symbol"], qty=qty, entry=entry, stop=stop, target=target,
                                      entry_ref_time=c["signal_time"], entry_time=str(utcnow()))
                print(f"دخول ورقي {c['symbol']} بسعر {entry:.6g} | مبلغ {entry * qty:.2f}$ | وقف {stop:.6g} هدف {target:.6g}")
    save_state(st)


def summary():
    if not os.path.exists(TRADES):
        print("لا صفقات مغلقة بعد.")
        return
    t = pd.read_csv(TRADES)
    w, l = t[t.pnl_usd > 0], t[t.pnl_usd <= 0]
    pf = w.pnl_usd.sum() / -l.pnl_usd.sum() if l.pnl_usd.sum() < 0 else float("inf")
    print(f"صفقات: {len(t)} | نجاح: {len(w) / len(t):.0%} | صافي: {t.pnl_usd.sum():+.2f}$ | متوسط R: {t.r_multiple.mean():+.2f}"
          f" | PF: {pf:.2f} | رسوم: {t.fees_usd.sum():.2f}$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--demo", action="store_true", help="بيانات مصطنعة للاختبار")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        return summary()
    if not args.once:
        ap.error("حدد --once أو --summary")
    cycle(args)


if __name__ == "__main__":
    main()
