#!/usr/bin/env python3
"""
sweep_bot.py - بوت ورقي مستقل: استراتيجية "سحب السيولة + شمعة الرفض" على فريم 15 دقيقة (شراء فقط).

الفكرة (من الفيديو):
  1) أربعة خطوط: أعلى سعر أمس، أدنى سعر أمس، أقرب قمة فوق أعلى أمس، أقرب قاع تحت أدنى أمس.
  2) لا تشتري لما السعر يكسر أدنى أمس. انتظر "سحب السيولة": السعر ينزل تحت أدنى أمس.
  3) بعدها انتظر "شمعة الرفض" (جون ويك): شمعة ذيلها السفلي طويل تحت أدنى أمس، يعني السعر رجع لفوق.
  4) ادخل شراء لما السعر يكسر قمة شمعة الرفض.
  5) الوقف تحت أدنى نقطة وصلها السحب. الهدف: أعلى سعر أمس (أول خط فوق).

القواعد بالأرقام (مثبتة، لا تُعدَّل أثناء التجربة):
  - اليوم بتوقيت UTC (مثل OKX). أعلى وأدنى أمس من شموع 15 دقيقة لليوم السابق.
  - شمعة الرفض: أدناها تحت أدنى أمس، وذيلها السفلي >= 50% من طولها، وإغلاقها في النص العلوي من الشمعة.
  - الدخول: أول شمعة خلال 4 شموع بعد شمعة الرفض تكسر قمتها، بسعر قمة الرفض (أو الافتتاح إذا فتحت فوقها).
  - أقرب قاع: أعلى قاع محوري (3 شموع يمين ويسار) تحت أدنى أمس خلال آخر 5 أيام قبل اليوم.
  - السحب يكون بين أدنى أمس وأقرب قاع: إذا كسر السعر أقرب قاع قبل الدخول يُلغى إعداد اليوم.
  - الوقف: تحت أقرب قاع بـ 0.1% (مثل الصندوق الأحمر في الفيديو). الهدف: أعلى أمس.
    نتخطى الصفقة إذا الهدف أقل من 1 ضعف مسافة الوقف.
  - STOP_MODE="sweep" نسخة بديلة: الوقف تحت أدنى نقطة في السحب (للمقارنة في الاختبار التاريخي فقط).
  - صفقة وحدة كحد أقصى لكل عملة في اليوم، ومركز واحد مفتوح فقط.
  - الخسارة عند الوقف 1 دولار، ورسوم 0.1% لكل جهة، وحد أقصى 500 دولار للصفقة، وخروج بعد 100 شمعة.
  - في الشمعة نفسها: إذا لمست الوقف والهدف، نفترض الوقف أولًا (متحفظ).

ورقي بالكامل: بلا مفاتيح وبلا أوامر. لا يلمس ملفات البوتات الأخرى.

الاستخدام:
  python sweep_bot.py --once          (من GitHub Actions كل 15 دقيقة)
  python sweep_bot.py --backtest      (اختبار على آخر شهر تقريبًا لكل العملات، يكتب data/sweep_backtest.txt)
  python sweep_bot.py --summary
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
STATE = os.path.join(DATA, "sweep_state.json")
TRADES = os.path.join(DATA, "sweep_trades.csv")
BACKTEST = os.path.join(DATA, "sweep_backtest.txt")
KILL = os.path.join(HERE, "KILL_SWEEP")
RISK_USD = 1.0
MAX_NOTIONAL = 500.0
FEE_RATE = 0.001
WICK_MIN = 0.5
REJ_EXPIRY = 4
STOP_BUF = 0.001
STOP_MODE = "nearest"
PIVOT = 3
LOOKBACK_DAYS = 5
MIN_RR = 1.0
MAX_HOLD = 100
FRESH_BARS = 2
LIVE_BARS = 600          # ~6 أيام: يكفي لأمس واليوم
BT_BARS = 3000           # ~31 يوم للاختبار


def utcnow():
    return pd.Timestamp.now("UTC").tz_localize(None).floor("s")


def get_df(sym, args, bars):
    if args.demo:
        return pb.demo_df(abs(hash(sym)) % 1000 + 1).iloc[-bars:]
    return fb.load_ccxt(pb.EXCHANGE, sym, pb.TF, bars)


def is_rejection(o, h, l, c, pdl):
    rng = h - l
    if rng <= 0 or l >= pdl:
        return False
    lower_wick = min(o, c) - l
    return lower_wick >= WICK_MIN * rng and c >= l + rng / 2


def nearest_low_below(l, start, end, level):
    """أعلى قاع محوري تحت level بين الشمعتين start وend (قبل اليوم الحالي)."""
    best = None
    for j in range(max(start, PIVOT), end - PIVOT):
        lj = l[j]
        if lj < level and lj <= l[j - PIVOT:j].min() and lj <= l[j + 1:j + 1 + PIVOT].min():
            if best is None or lj > best:
                best = lj
    return best


def find_setups(df, stop_mode=None):
    """كل إعدادات الدخول في البيانات: قائمة dict فيها entry_i (رقم شمعة الدخول) والدخول والوقف والهدف."""
    stop_mode = stop_mode or STOP_MODE
    out = []
    days = df.index.normalize()
    uniq = days.unique()
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    pos = {d: (days == d).nonzero()[0] for d in uniq}
    for k in range(1, len(uniq)):
        prev, today = pos[uniq[k - 1]], pos[uniq[k]]
        if len(prev) < 80:          # يوم أمس ناقص: نتخطاه
            continue
        pdh, pdl = h[prev].max(), l[prev].min()
        first = pos[uniq[max(0, k - LOOKBACK_DAYS)]][0]
        near = nearest_low_below(l, first, today[0], pdl)
        if stop_mode == "nearest" and near is None:
            continue
        swept, sweep_low, rej = False, float("inf"), None
        for i in today:
            if stop_mode == "nearest" and l[i] < near:      # كسر أقرب قاع: إلغاء اليوم
                break
            if rej is not None:
                if i - rej > REJ_EXPIRY:
                    rej = None
                elif h[i] > h[rej]:
                    entry = max(h[rej], o[i])
                    stop = (near if stop_mode == "nearest" else sweep_low) * (1 - STOP_BUF)
                    if stop < entry < pdh and (pdh - entry) >= MIN_RR * (entry - stop):
                        out.append(dict(entry_i=int(i), signal_time=str(df.index[rej]), entry=float(entry),
                                        stop=float(stop), target=float(pdh), pdl=float(pdl)))
                    break           # صفقة وحدة كحد أقصى في اليوم
            if not swept and l[i] < pdl:
                swept = True
            if swept:
                sweep_low = min(sweep_low, l[i])
                if is_rejection(o[i], h[i], l[i], c[i], pdl):
                    rej = i
    return out


def simulate(df, s):
    """من شمعة الدخول: (سبب، سعر خروج، رقم شمعة الخروج) أو (None، None، None) إذا ما زالت مفتوحة."""
    lo, hi, cl = df["low"].to_numpy(), df["high"].to_numpy(), df["close"].to_numpy()
    start = s["entry_i"]
    for i in range(start, len(df)):
        if lo[i] <= s["stop"]:
            return "stop", s["stop"], i
        if hi[i] >= s["target"]:
            return "target", s["target"], i
        if i - start + 1 >= MAX_HOLD:
            return "timeout", float(cl[i]), i
    return None, None, None


def pnl_of(entry, stop, px):
    q = size_for(entry, stop, RISK_USD, MAX_NOTIONAL)
    gross = (px - entry) * q
    fees = (entry + px) * q * FEE_RATE
    return q, gross, fees, gross - fees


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
    df = get_df(p["symbol"], args, LIVE_BARS)
    idx = df.index.get_indexer([pd.Timestamp(p["entry_bar"])])[0]
    if idx < 0:
        idx = int((df.index >= pd.Timestamp(p["entry_bar"])).argmax())
    reason, px, _ = simulate(df, dict(entry_i=idx, stop=p["stop"], target=p["target"]))
    if reason is None:
        print(f"مركز مفتوح: {p['symbol']} | شموع منذ الدخول {len(df) - idx}")
        return
    q, gross, fees, pnl = pnl_of(p["entry"], p["stop"], px)
    st["total_pnl"] += pnl
    st["trades"] += 1
    log_trade(dict(symbol=p["symbol"], signal_time=p["signal_time"], entry_bar=p["entry_bar"], entry=p["entry"],
                   stop=p["stop"], target=p["target"], exit_time=str(utcnow()), exit=px, qty=q,
                   notional=round(p["entry"] * q, 2), gross_usd=round(gross, 4), fees_usd=round(fees, 4),
                   pnl_usd=round(pnl, 4), r_multiple=round(pnl / RISK_USD, 3), reason=reason))
    print(f"أُغلق {p['symbol']} ({reason}) | صافي {pnl:+.4f}$ | الكلي {st['total_pnl']:+.2f}$ بعد {st['trades']} صفقة")
    st["position"] = None


def cycle(args):
    if os.path.exists(KILL):
        print("ملف KILL_SWEEP موجود: التوقف.")
        return
    st = load_state()
    if st["position"]:
        manage(st, args)
    if not st["position"]:
        cands = []
        for sym in pb.SYMBOLS:
            try:
                df = get_df(sym, args, LIVE_BARS)
                for s in find_setups(df):
                    if s["entry_i"] >= len(df) - FRESH_BARS:
                        s.update(symbol=sym, entry_bar=str(df.index[s["entry_i"]]), last=float(df["close"].iloc[-1]))
                        cands.append(s)
            except Exception as e:
                print(f"تخطي {sym}: {str(e)[:80]}")
        cands = [c for c in cands if f"{c['symbol']}|{c['signal_time']}" not in st["seen"]]
        if not cands:
            print("لا إعداد سحب سيولة جديد الآن.")
        else:
            st["seen"] = (st["seen"] + [f"{x['symbol']}|{x['signal_time']}" for x in cands])[-500:]
            c = sorted(cands, key=lambda x: x["entry_bar"])[-1]
            if not (c["stop"] < c["last"] < c["target"]):
                print(f"تخطي {c['symbol']}: السعر الحالي {c['last']} خارج الوقف/الهدف")
            else:
                q = size_for(c["entry"], c["stop"], RISK_USD, MAX_NOTIONAL)
                st["position"] = {k: c[k] for k in ("symbol", "signal_time", "entry_bar", "entry", "stop", "target")}
                st["position"]["qty"] = q
                print(f"دخول ورقي {c['symbol']} بسعر {c['entry']:.6g} (كسر قمة شمعة الرفض) | مبلغ {c['entry'] * q:.2f}$"
                      f" | وقف {c['stop']:.6g} هدف (أعلى أمس) {c['target']:.6g}")
    save_state(st)


def stats(t, label):
    if t.empty:
        return f"{label}: لا صفقات"
    w, l = t[t.pnl_usd > 0], t[t.pnl_usd <= 0]
    pf = w.pnl_usd.sum() / -l.pnl_usd.sum() if l.pnl_usd.sum() < 0 else float("inf")
    return (f"{label}: صفقات={len(t)} | نجاح={len(w) / len(t):.0%} | صافي={t.pnl_usd.sum():+.2f}$ (متوسط {t.pnl_usd.mean():+.3f}R)"
            f" | PF={pf:.2f} | متوسط الهدف={t.target_r.mean():.2f}R | رسوم={t.fees_usd.sum():.2f}$")


def run_bt(dfs, mode):
    rows = []
    for sym, df in dfs.items():
        for st in find_setups(df, mode):
            reason, px, j = simulate(df, st)
            if reason is None:
                continue
            q, gross, fees, pnl = pnl_of(st["entry"], st["stop"], px)
            rows.append(dict(symbol=sym, entry_bar=str(df.index[st["entry_i"]]), reason=reason, pnl_usd=pnl, fees_usd=fees,
                             target_r=(st["target"] - st["entry"]) / (st["entry"] - st["stop"]), bars=j - st["entry_i"] + 1))
    return pd.DataFrame(rows)


def backtest(args):
    dfs = {}
    for sym in pb.SYMBOLS:
        try:
            dfs[sym] = get_df(sym, args, BT_BARS)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
    lines = ["اختبار تاريخي لاستراتيجية سحب السيولة + شمعة الرفض (شراء فقط، 15 دقيقة، آخر ~31 يوم، 20 عملة)",
             "كل إعداد يُحسب لحاله (بدون شرط مركز واحد)، خسارة 1$ عند الوقف، رسوم 0.1% لكل جهة.", ""]
    for mode, label in (("nearest", "الوقف تحت أقرب قاع (المعتمد)"), ("sweep", "الوقف تحت أدنى السحب (بديل)")):
        t = run_bt(dfs, mode)
        lines.append(f"== {label}")
        if t.empty:
            lines.append("لا صفقات.")
            continue
        lines.append(stats(t, "الكل"))
        lines.append(f"أسباب الخروج: {t.reason.value_counts().to_dict()} | متوسط مدة الصفقة: {t.bars.mean():.0f} شمعة")
        nd = max(t.entry_bar.str[:10].nunique(), 1)
        lines.append(f"أيام فيها صفقات: {nd} | صفقات في اليوم: {len(t) / nd:.1f}")
        by = t.groupby("symbol").pnl_usd.sum()
        lines.append(f"عملات رابحة: {(by > 0).sum()}/{len(by)}")
        lines.append("حسب العملة (صافي $): " + ", ".join(f"{k.split('/')[0]} {v:+.2f}" for k, v in by.sort_values().items()))
        lines.append("")
    txt = "\n".join(lines)
    os.makedirs(DATA, exist_ok=True)
    open(BACKTEST, "w").write(txt + "\n")
    print(txt)


def summary():
    if not os.path.exists(TRADES):
        print("لا صفقات مغلقة بعد.")
        return
    t = pd.read_csv(TRADES)
    t["target_r"] = (t.target - t.entry) / (t.entry - t.stop)
    print(stats(t, "الورقي"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--demo", action="store_true", help="بيانات مصطنعة للاختبار")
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
