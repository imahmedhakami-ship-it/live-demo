#!/usr/bin/env python3
"""
regime_bot.py - بوت ورقي مستقل (نسخة من cloud_bot + فلتر اتجاه السوق): نسخة من risk_bot (إشارات الفيصل على 15 دقيقة، خسارة 1 دولار عند الوقف، رسوم 0.1%)
مع فلترين:
(1) اتجاه السوق كله: آخر إغلاق يومي مكتمل للبيتكوين فوق متوسط 50 يوم، وإلا ما يشتري أي عملة.
(2) لا يأخذ إشارة الفيصل إلا إذا كان آخر إغلاق لشمعة الساعة فوق سحابة الإيشيموكو على فريم الساعة.
يعني الاتجاه من فريم الساعة، والدخول من فريم الربع ساعة. الفرق الوحيد عن risk_bot هو هذا الفلتر، حتى تكون المقارنة واضحة.

ورقي بالكامل: بلا مفاتيح وبلا أوامر على أي منصة. الأسعار من بيانات OKX الحقيقية.
لا يلمس ملفات live_bot (data/live_state.json و data/live_trades.csv).

قواعد التنفيذ الورقي:
  - الدخول بسعر إغلاق آخر شمعة لحظة التشغيل، والكمية = RISK_USD / (سعر الدخول - الوقف).
  - الخروج بسعر الوقف أو الهدف إذا لمسته شمعة (الوقف أولًا إذا لمس الاثنين في نفس الشمعة)، أو بآخر إغلاق عند انتهاء MAX_HOLD.
  - رسوم 0.1% لكل جهة تُخصم من الربح.
  - مركز واحد فقط، وحد أقصى لمبلغ الصفقة MAX_NOTIONAL حتى لا يكبر الحجم كثيرًا عند وقف قريب جدًا.

الاستخدام:
  python regime_bot.py --once           (من GitHub Actions كل 15 دقيقة)
  python regime_bot.py --summary        (ملخص النتائج)
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import live_bot as lb          # noqa: E402  (نفس الإشارات ونفس جلب البيانات)
import faisal_bot as fb        # noqa: E402
import ichimoku_bot as ib      # noqa: E402
import paper_bot as pb         # noqa: E402

DATA = os.path.join(HERE, "data")
STATE = os.path.join(DATA, "regime_state.json")
TRADES = os.path.join(DATA, "regime_trades.csv")
KILL = os.path.join(HERE, "KILL_REGIME")
RISK_USD = 1.0
MAX_NOTIONAL = 500.0
FEE_RATE = 0.001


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


def size_for(entry, stop, risk, max_notional):
    """الكمية بحيث خسارة الوقف (قبل الرسوم) = risk، مع سقف لمبلغ الصفقة."""
    dist = entry - stop
    if dist <= 0:
        return 0.0
    qty = risk / dist
    if qty * entry > max_notional:
        qty = max_notional / entry
    return qty


def market_up(args):
    """البيتكوين: آخر شمعة يومية مكتملة فوق متوسط 50 يوم."""
    if args.demo:
        d = lb.get_df("BTC/USDT", args).resample("1D").agg(dict(close="last")).dropna()
    else:
        d = fb.load_ccxt(pb.EXCHANGE, "BTC/USDT", "1d", 120)
    sma = d["close"].rolling(50).mean().iloc[-1]
    last = float(d["close"].iloc[-1])
    return (not pd.isna(sma)) and last > sma, last, float(sma) if not pd.isna(sma) else None


def get_1h(sym, args):
    if args.demo:
        d = lb.get_df(sym, args)
        return d.resample("1h").agg(dict(open="first", high="max", low="min", close="last", volume="sum")).dropna().iloc[-200:]
    return fb.load_ccxt(pb.EXCHANGE, sym, "1h", 200)


def above_1h_cloud(sym, args):
    """آخر إغلاق لشمعة ساعة مكتملة فوق أعلى السحابة (سبان A وسبان B) على فريم الساعة."""
    h = get_1h(sym, args)
    ich = ib.ichimoku(h).iloc[-1]
    top = max(ich["span_a"], ich["span_b"])
    if pd.isna(top):
        return False, None
    return float(h["close"].iloc[-1]) > top, float(top)


def manage(st, args):
    p = st["position"]
    df = lb.get_df(p["symbol"], args)
    bars = df[df.index > pd.Timestamp(p["entry_ref_time"])]
    reason, px = None, None
    for _, r in bars.iterrows():
        if r["low"] <= p["stop"]:
            reason, px = "stop", p["stop"]
            break
        if r["high"] >= p["target"]:
            reason, px = "target", p["target"]
            break
    if reason is None and len(bars) >= lb.MAX_HOLD:
        reason, px = "timeout", float(df["close"].iloc[-1])
    if reason is None:
        print(f"مركز مفتوح: {p['symbol']} | شموع منذ الإشارة {len(bars)}")
        return
    q = p["qty"]
    gross = (px - p["entry"]) * q
    fees = (p["entry"] * q + px * q) * FEE_RATE
    pnl = gross - fees
    st["total_pnl"] += pnl
    st["trades"] += 1
    log_trade(dict(symbol=p["symbol"], signal_time=p["entry_ref_time"], entry_time=p["entry_time"], entry=p["entry"],
                   stop=p["stop"], target=p["target"], exit_time=str(lb.utcnow()), exit=px, qty=q,
                   notional=round(p["entry"] * q, 2), gross_usd=round(gross, 4), fees_usd=round(fees, 4),
                   pnl_usd=round(pnl, 4), r_multiple=round(pnl / RISK_USD, 3), reason=reason))
    print(f"أُغلق {p['symbol']} ({reason}) | صافي {pnl:+.4f}$ | الكلي {st['total_pnl']:+.2f}$ بعد {st['trades']} صفقة")
    st["position"] = None


def cycle(args):
    if os.path.exists(KILL):
        print("ملف KILL_REGIME موجود: التوقف.")
        return
    st = load_state()
    if st["position"]:
        manage(st, args)
    if not st["position"]:
        cands, last_px = [], {}
        for sym in pb.SYMBOLS:
            try:
                df = lb.get_df(sym, args)
                last_px[sym] = float(df["close"].iloc[-1])
                cands += lb.fresh_long_signals(df, sym)
            except Exception as e:
                print(f"تخطي {sym}: {str(e)[:80]}")
        cands = [c for c in cands if f"{c['symbol']}|{c['signal_time']}" not in st["seen"]]
        if cands:
            st["seen"] = (st["seen"] + [f"{x['symbol']}|{x['signal_time']}" for x in cands])[-500:]
            up, btc, sma = market_up(args)
            if not up:
                print(f"السوق نازل: البيتكوين {btc} تحت متوسط 50 يوم ({sma}). لا شراء الآن.")
                cands = []
            for c in sorted(cands, key=lambda x: x["signal_time"], reverse=True):   # الأحدث أولًا، أول إشارة تعدي الفلتر
                entry = last_px[c["symbol"]]
                ok, top = above_1h_cloud(c["symbol"], args)
                if not ok:
                    print(f"تخطي {c['symbol']}: السعر على فريم الساعة مو فوق السحابة (أعلى السحابة {top})")
                    continue
                if not (c["stop"] < entry < c["target"]):
                    print(f"تخطي {c['symbol']}: السعر الحالي {entry} خارج الوقف/الهدف")
                    continue
                qty = size_for(entry, c["stop"], RISK_USD, MAX_NOTIONAL)
                st["position"] = dict(symbol=c["symbol"], qty=qty, entry=entry, stop=c["stop"], target=c["target"],
                                      entry_ref_time=c["signal_time"], entry_time=str(lb.utcnow()))
                print(f"دخول ورقي {c['symbol']} بسعر {entry:.6g} | كمية {qty:.6g} (مبلغ {entry * qty:.2f}$)"
                      f" | وقف {c['stop']:.6g} هدف {c['target']:.6g} | الخسارة عند الوقف ~{RISK_USD}$")
                break
        else:
            print("لا إشارة شراء جديدة الآن.")
    save_state(st)


def summary():
    if not os.path.exists(TRADES):
        print("لا صفقات مغلقة بعد.")
        return
    t = pd.read_csv(TRADES)
    w = t[t.pnl_usd > 0]
    l = t[t.pnl_usd <= 0]
    pf = w.pnl_usd.sum() / -l.pnl_usd.sum() if len(l) and l.pnl_usd.sum() < 0 else float("inf")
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
