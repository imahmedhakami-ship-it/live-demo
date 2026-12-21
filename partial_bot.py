#!/usr/bin/env python3
"""
partial_bot.py - بوت ورقي رابع مستقل: نفس استراتيجية الفيصل ونفس الإشارات والوقف والهدف ونفس مخاطرة 1 دولار (مثل risk_bot)،
والفرق في إدارة الصفقة فقط:
  - عند وصول الربح إلى 1R (مسافة تساوي مسافة الوقف) يقفل نص الكمية،
    وإذا كان الهدف أقرب من 1R يقفل النص في منتصف المسافة بين الدخول والهدف.
  - بعدها ينقل الوقف لسعر الدخول (تعادل)، والنص الباقي يكمل للهدف الأصلي أو يخرج على التعادل.
الهدف: تقليل الصفقات اللي كانت رابحة ورجعت خسرت، وجعل الربح أثبت.

قواعد التنفيذ الورقي (متحفظة):
  - الدخول بآخر إغلاق، والكمية بحيث الخسارة عند الوقف = 1 دولار (حد أقصى 500 دولار للصفقة).
  - في كل شمعة: إذا لمست الوقف يُفترض أنه ضُرب أولًا. وإذا أُخذ النص وأغلقت نفس الشمعة تحت سعر الدخول يخرج الباقي على التعادل.
  - رسوم 0.1% على كل عملية (الدخول، قفل النص، الخروج الأخير). الخروج بعد 100 شمعة بآخر إغلاق.
ورقي بالكامل: بلا مفاتيح وبلا أوامر، ولا يلمس ملفات البوتات الأخرى.

الاستخدام:
  python partial_bot.py --once       (من GitHub Actions كل 15 دقيقة)
  python partial_bot.py --summary
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import live_bot as lb          # noqa: E402
import paper_bot as pb         # noqa: E402
from risk_bot import size_for  # noqa: E402

DATA = os.path.join(HERE, "data")
STATE = os.path.join(DATA, "partial_state.json")
TRADES = os.path.join(DATA, "partial_trades.csv")
KILL = os.path.join(HERE, "KILL_PARTIAL")
RISK_USD = 1.0
MAX_NOTIONAL = 500.0
FEE_RATE = 0.001
PARTIAL_R = 1.0
PARTIAL_FRAC = 0.5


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


def partial_level(entry, stop, target):
    lvl = entry + PARTIAL_R * (entry - stop)
    return lvl if lvl < target else entry + (target - entry) / 2


def simulate(p, bars, max_hold, last_close):
    """يمشي على الشموع بعد الإشارة. يرجع (حالة محدثة، سبب الإغلاق أو None، سعر الخروج للباقي)."""
    for k, (_, r) in enumerate(bars.iterrows()):
        if k < p.get("bars_done", 0):
            continue
        p["bars_done"] = k + 1
        if r["low"] <= p["cur_stop"]:
            return "breakeven" if p["partial_done"] else "stop", p["cur_stop"]
        if not p["partial_done"] and r["high"] >= p["partial_px"]:
            p["partial_done"] = True
            p["cur_stop"] = p["entry"]
            if r["high"] >= p["target"]:
                return "target", p["target"]
            if r["low"] <= p["entry"] and r["close"] < p["entry"]:   # نفس الشمعة أغلقت تحت الدخول: خروج على التعادل
                return "breakeven", p["entry"]
            continue
        if r["high"] >= p["target"]:
            return "target", p["target"]
    if len(bars) >= max_hold:
        return "timeout", last_close
    return None, None


def manage(st, args):
    p = st["position"]
    df = lb.get_df(p["symbol"], args)
    bars = df[df.index > pd.Timestamp(p["entry_ref_time"])]
    reason, px = simulate(p, bars, lb.MAX_HOLD, float(df["close"].iloc[-1]))
    if reason is None:
        print(f"مركز مفتوح: {p['symbol']} | نص مقفول: {'نعم' if p['partial_done'] else 'لا'} | شموع {len(bars)}")
        return
    q, e = p["qty"], p["entry"]
    qp = q * PARTIAL_FRAC if p["partial_done"] else 0.0
    qr = q - qp
    gross = (p["partial_px"] - e) * qp + (px - e) * qr
    fees = (e * q + p["partial_px"] * qp + px * qr) * FEE_RATE
    pnl = gross - fees
    st["total_pnl"] += pnl
    st["trades"] += 1
    log_trade(dict(symbol=p["symbol"], signal_time=p["entry_ref_time"], entry_time=p["entry_time"], entry=e,
                   stop=p["stop"], partial_px=p["partial_px"], target=p["target"], partial_done=p["partial_done"],
                   exit_time=str(lb.utcnow()), exit=px, qty=q, notional=round(e * q, 2),
                   gross_usd=round(gross, 4), fees_usd=round(fees, 4), pnl_usd=round(pnl, 4),
                   r_multiple=round(pnl / RISK_USD, 3), reason=reason))
    print(f"أُغلق {p['symbol']} ({reason}) | صافي {pnl:+.4f}$ | الكلي {st['total_pnl']:+.2f}$ بعد {st['trades']} صفقة")
    st["position"] = None


def cycle(args):
    if os.path.exists(KILL):
        print("ملف KILL_PARTIAL موجود: التوقف.")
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
        if not cands:
            print("لا إشارة شراء جديدة الآن.")
        else:
            st["seen"] = (st["seen"] + [f"{x['symbol']}|{x['signal_time']}" for x in cands])[-500:]
            c = sorted(cands, key=lambda x: x["signal_time"])[-1]
            entry = last_px[c["symbol"]]
            if not (c["stop"] < entry < c["target"]):
                print(f"تخطي {c['symbol']}: السعر الحالي {entry} خارج الوقف/الهدف")
            else:
                qty = size_for(entry, c["stop"], RISK_USD, MAX_NOTIONAL)
                pp = partial_level(entry, c["stop"], c["target"])
                st["position"] = dict(symbol=c["symbol"], qty=qty, entry=entry, stop=c["stop"], cur_stop=c["stop"],
                                      partial_px=pp, partial_done=False, target=c["target"],
                                      entry_ref_time=c["signal_time"], entry_time=str(lb.utcnow()), bars_done=0)
                print(f"دخول ورقي {c['symbol']} بسعر {entry:.6g} | مبلغ {entry * qty:.2f}$ | وقف {c['stop']:.6g}"
                      f" | قفل النص {pp:.6g} | هدف {c['target']:.6g}")
    save_state(st)


def summary():
    if not os.path.exists(TRADES):
        print("لا صفقات مغلقة بعد.")
        return
    t = pd.read_csv(TRADES)
    w, l = t[t.pnl_usd > 0], t[t.pnl_usd <= 0]
    pf = w.pnl_usd.sum() / -l.pnl_usd.sum() if l.pnl_usd.sum() < 0 else float("inf")
    print(f"صفقات: {len(t)} | نجاح: {len(w) / len(t):.0%} | صافي: {t.pnl_usd.sum():+.2f}$ | متوسط R: {t.r_multiple.mean():+.2f}"
          f" | PF: {pf:.2f} | رسوم: {t.fees_usd.sum():.2f}$ | قفل نص: {t.partial_done.mean():.0%}")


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
