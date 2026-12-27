#!/usr/bin/env python3
"""
fib_bot.py - بوت ورقي مستقل: استراتيجية سكالبينج "كسر الهيكل + فيبوناتشي 0.70-0.78" على فريم 5 دقائق (شراء فقط).

الفكرة (من الفيديو):
  1) السوق في ترند صاعد. انتظر كسر هيكل (BOS): السعر يغلق فوق آخر قمة.
  2) اسحب فيبوناتشي من آخر قاع (قبل الكسر) إلى القمة الجديدة، وخلّ مستويين بس: 0.70 و0.78.
  3) بينهم "منطقة التداول". انتظر السعر يرجع للمنطقة ويعطيك تأكيد صعودي (شمعة خضراء).
  4) ادخل شراء، الستوب تحت المنطقة، والهدف على الأقل ضعف المخاطرة (1 إلى 2).

القواعد بالأرقام (مثبتة، لا تُعدَّل أثناء التجربة):
  - القمم والقيعان: محورية بـ 3 شموع يمين ويسار (تتأكد بعد 3 شموع).
  - الترند الصاعد: الإغلاق فوق متوسط EMA50 لحظة الكسر.
  - BOS: إغلاق فوق آخر قمة محورية ما انكسرت. آخر قاع = أدنى سعر بين تلك القمة وشمعة الكسر.
  - القمة الجديدة تتحدث مع الصعود لين يلمس السعر المنطقة، وبعدها تثبت.
  - التأكيد: شمعة خضراء (إغلاق > افتتاح) تغلق داخل المنطقة أو فوقها بقليل (لا تتجاوز مستوى 0.5).
  - الدخول بسعر إغلاق شمعة التأكيد. الستوب: مستوى 0.85 (تحت المنطقة). الهدف: 2 ضعف المخاطرة.
  - يُلغى الإعداد إذا نزل السعر للستوب قبل التأكيد، أو مرت 150 شمعة، أو صار كسر هيكل جديد قبل لمس المنطقة.
  - نتخطى الصفقة إذا مسافة الستوب أقل من 1% (حتى لا تأكل الرسوم الربح). كانت 0.15% قبل 26 ديسمبر 2026.
  - صفقة وحدة مفتوحة لكل عملة. خسارة 1$ عند الستوب، رسوم 0.1% لكل جهة، حد أقصى 500$ للصفقة، خروج بعد 150 شمعة.
  - إذا لمست الشمعة الستوب والهدف معًا، نفترض الستوب أولًا (متحفظ).

التشغيل: كل 15 دقيقة يقرأ آخر شموع 5 دقائق، يسجّل كل صفقة جديدة دخلت بعد بداية التجربة، ويحدّث المفتوحة.
ورقي بالكامل: بلا مفاتيح وبلا أوامر. لا يلمس ملفات البوتات الأخرى.

الاستخدام:
  python fib_bot.py --once          (من GitHub Actions)
  python fib_bot.py --backtest      (اختبار على آخر ~30 يوم، يكتب data/fib_backtest.txt)
  python fib_bot.py --summary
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
TAG = os.environ.get("FIB_TAG", "fib")      # نسخة ثانية من البوت تستخدم ملفات مستقلة (مثل fib07)
STATE = os.path.join(DATA, f"{TAG}_state.json")
TRADES = os.path.join(DATA, f"{TAG}_trades.csv")
BACKTEST = os.path.join(DATA, f"{TAG}_backtest.txt")
KILL = os.path.join(HERE, "KILL_" + TAG.upper())
TF = "5m"
RISK_USD = 1.0
MAX_NOTIONAL = 500.0
FEE_RATE = 0.001
PIVOT = 3
EMA_LEN = 50
ZONE_TOP, ZONE_BOT, STOP_LVL, MAX_CONFIRM_LVL = 0.70, 0.78, 0.85, 0.5
R_TARGET = 2.0
MIN_STOP = float(os.environ.get("FIB_MIN_STOP", 0.01))  # من 26 ديسمبر: أقل ستوب 1% (أفضل نسخة في الاختبار التاريخي؛ 0.15% أكلتها الرسوم)
EXPIRY = 150
MAX_HOLD = 150
LIVE_BARS = 1500         # ~5 أيام
BT_BARS = 8640           # ~30 يوم


def utcnow():
    return pd.Timestamp.now("UTC").tz_localize(None).floor("s")


def get_df(sym, args, bars):
    if args.demo:
        d = pb.demo_df(abs(hash(sym)) % 1000 + 1).iloc[-bars:].copy()
        d.index = pd.date_range(end=utcnow().floor("5min"), periods=len(d), freq="5min")
        return d
    return fb.load_ccxt(pb.EXCHANGE, sym, TF, bars)


def find_setups(df):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    ema = df["close"].ewm(span=EMA_LEN, adjust=False).mean().to_numpy()
    n, out = len(df), []
    last_ph, ph_idx, ph_broken = None, None, True
    act = None
    for i in range(n):
        j = i - PIVOT                      # تأكيد القمة المحورية عند j
        if j >= PIVOT and h[j] == h[j - PIVOT:j + PIVOT + 1].max():
            last_ph, ph_idx, ph_broken = h[j], j, False
        bos = last_ph is not None and not ph_broken and c[i] > last_ph and c[i] > ema[i] and i > EMA_LEN
        if bos and (act is None or not act["touched"]):
            act = dict(lo=l[ph_idx:i + 1].min(), hi=h[i], start=i, touched=False)
            ph_broken = True
            continue
        if bos:
            ph_broken = True
        if act is None:
            continue
        if i - act["start"] > EXPIRY:
            act = None
            continue
        hi, lo = act["hi"], act["lo"]
        rng = hi - lo
        if rng <= 0:
            act = None
            continue
        z_top, z_bot, stop = hi - ZONE_TOP * rng, hi - ZONE_BOT * rng, hi - STOP_LVL * rng
        if not act["touched"]:
            if l[i] <= z_top:
                act["touched"] = True
            else:
                act["hi"] = max(hi, h[i])
                continue
        if l[i] <= stop:
            act = None
            continue
        if c[i] > o[i] and c[i] >= z_bot and c[i] <= hi - MAX_CONFIRM_LVL * rng:
            entry = c[i]
            if (entry - stop) / entry >= MIN_STOP:
                out.append(dict(entry_i=i, entry=float(entry), stop=float(stop),
                                target=float(entry + R_TARGET * (entry - stop)),
                                bos_time=str(df.index[act["start"]]), fib_lo=float(lo), fib_hi=float(hi)))
            act = None
    return out


def simulate(df, s, start_offset=1):
    lo, hi, cl = df["low"].to_numpy(), df["high"].to_numpy(), df["close"].to_numpy()
    st = s["entry_i"] + start_offset          # الدخول على إغلاق شمعة التأكيد، فنبدأ من اللي بعدها
    for i in range(st, len(df)):
        if lo[i] <= s["stop"]:
            return "stop", s["stop"], i
        if hi[i] >= s["target"]:
            return "target", s["target"], i
        if i - s["entry_i"] >= MAX_HOLD:
            return "timeout", float(cl[i]), i
    return None, None, None


def pnl_of(entry, stop, px):
    q = size_for(entry, stop, RISK_USD, MAX_NOTIONAL)
    gross = (px - entry) * q
    fees = (entry + px) * q * FEE_RATE
    return q, gross, fees, gross - fees


def non_overlapping(df, setups):
    """صفقة وحدة مفتوحة لكل عملة: نتخطى أي إعداد يدخل قبل خروج اللي قبله."""
    res, busy_until = [], -1
    for s in setups:
        if s["entry_i"] <= busy_until:
            continue
        reason, px, j = simulate(df, s)
        res.append((s, reason, px, j))
        busy_until = j if j is not None else len(df)
    return res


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


def close_trade(st, sym, p, reason, px, exit_time):
    q, gross, fees, pnl = pnl_of(p["entry"], p["stop"], px)
    st["total_pnl"] += pnl
    st["trades"] += 1
    log_trade(dict(symbol=sym, bos_time=p["bos_time"], entry_bar=p["entry_bar"], entry=p["entry"], stop=p["stop"],
                   target=p["target"], exit_bar=exit_time, exit=px, qty=q, notional=round(p["entry"] * q, 2),
                   gross_usd=round(gross, 4), fees_usd=round(fees, 4), pnl_usd=round(pnl, 4),
                   r_multiple=round(pnl / RISK_USD, 3), reason=reason))
    print(f"أُغلق {sym} ({reason}) | صافي {pnl:+.4f}$ | الكلي {st['total_pnl']:+.2f}$ بعد {st['trades']} صفقة")


def cycle(args):
    if os.path.exists(KILL):
        print(f"ملف KILL_{TAG.upper()} موجود: التوقف.")
        return
    st = load_state()
    start = pd.Timestamp(st["start"])
    opened = 0
    for sym in pb.SYMBOLS:
        try:
            df = get_df(sym, args, LIVE_BARS)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
            continue
        p = st["open"].get(sym)
        if p:                                       # تحديث الصفقة المفتوحة
            idx = df.index.get_indexer([pd.Timestamp(p["entry_bar"])])[0]
            if idx < 0:
                idx = int((df.index > pd.Timestamp(p["entry_bar"])).argmax()) - 1
            reason, px, j = simulate(df, dict(entry_i=idx, stop=p["stop"], target=p["target"]))
            if reason is None:
                continue
            close_trade(st, sym, p, reason, px, str(df.index[j]))
            del st["open"][sym]
            free_from = df.index[j]
        else:
            free_from = start
        for s in find_setups(df):                   # صفقات جديدة بعد بداية التجربة وبعد آخر خروج
            t = df.index[s["entry_i"]]
            key = f"{sym}|{t}"
            if t <= free_from or key in st["seen"]:
                continue
            st["seen"] = (st["seen"] + [key])[-2000:]
            p = dict(entry_bar=str(t), entry=s["entry"], stop=s["stop"], target=s["target"], bos_time=s["bos_time"])
            reason, px, j = simulate(df, s)
            if reason is None:
                st["open"][sym] = p
                opened += 1
                print(f"دخول ورقي {sym} {t} بسعر {s['entry']:.6g} | ستوب {s['stop']:.6g} | هدف {s['target']:.6g}")
                break
            close_trade(st, sym, p, reason, px, str(df.index[j]))   # دخلت وطلعت بين تشغيلين
            free_from = df.index[j]
    print(f"صفقات مفتوحة: {len(st['open'])} | جديدة هذا التشغيل: {opened}")
    save_state(st)


# ---------------- الاختبار التاريخي ----------------
def stats(t, label):
    if t.empty:
        return f"{label}: لا صفقات"
    w, l = t[t.pnl_usd > 0], t[t.pnl_usd <= 0]
    pf = w.pnl_usd.sum() / -l.pnl_usd.sum() if l.pnl_usd.sum() < 0 else float("inf")
    return (f"{label}: صفقات={len(t)} | نجاح={len(w) / len(t):.0%} | صافي={t.pnl_usd.sum():+.2f}$ (متوسط {t.pnl_usd.mean():+.3f}R)"
            f" | PF={pf:.2f} | رسوم={t.fees_usd.sum():.2f}$ | قبل الرسوم={t.gross_usd.sum():+.2f}$")


def backtest(args):
    rows = []
    for sym in pb.SYMBOLS:
        try:
            df = get_df(sym, args, BT_BARS)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
            continue
        for s, reason, px, j in non_overlapping(df, find_setups(df)):
            if reason is None:
                continue
            q, gross, fees, pnl = pnl_of(s["entry"], s["stop"], px)
            rows.append(dict(symbol=sym, entry_bar=str(df.index[s["entry_i"]]), reason=reason, pnl_usd=pnl,
                             gross_usd=gross, fees_usd=fees, stop_pct=(s["entry"] - s["stop"]) / s["entry"],
                             bars=j - s["entry_i"]))
    t = pd.DataFrame(rows)
    lines = ["اختبار تاريخي: كسر الهيكل + فيبوناتشي 0.70-0.78 (شراء فقط، 5 دقائق، آخر ~30 يوم، 20 عملة)",
             "صفقة وحدة لكل عملة في نفس الوقت، خسارة 1$ عند الستوب، رسوم 0.1% لكل جهة، هدف 2R.", ""]
    if t.empty:
        lines.append("لا صفقات.")
    else:
        lines.append(stats(t, "الكل"))
        lines.append(f"أسباب الخروج: {t.reason.value_counts().to_dict()} | متوسط المدة: {t.bars.mean():.0f} شمعة"
                     f" | متوسط مسافة الستوب: {t.stop_pct.mean():.2%}")
        nd = max(t.entry_bar.str[:10].nunique(), 1)
        lines.append(f"أيام: {nd} | صفقات في اليوم: {len(t) / nd:.1f}")
        by = t.groupby("symbol").pnl_usd.sum()
        lines.append(f"عملات رابحة: {(by > 0).sum()}/{len(by)}")
        lines.append("حسب العملة (صافي $): " + ", ".join(f"{k.split('/')[0]} {v:+.2f}" for k, v in by.sort_values().items()))
        half = t.sort_values("entry_bar")
        mid = len(half) // 2
        lines.append(stats(half.iloc[:mid], "النص الأول من الشهر"))
        lines.append(stats(half.iloc[mid:], "النص الثاني من الشهر"))
    txt = "\n".join(lines)
    os.makedirs(DATA, exist_ok=True)
    open(BACKTEST, "w").write(txt + "\n")
    print(txt)


VARIANTS = [  # (الفريم، أقل مسافة ستوب، عدد الشموع)
    ("5m", 0.0015, 8640), ("5m", 0.01, 8640),
    ("15m", 0.0015, 8640), ("15m", 0.01, 8640),
    ("1h", 0.0015, 4320), ("1h", 0.01, 4320),
]
PERIOD = {"5m": "30 يوم", "15m": "90 يوم", "1h": "180 يوم"}
if os.environ.get("FIB_VARIANTS"):           # مثال: 5m:0.003:8640,5m:0.005:8640
    VARIANTS = [(a, float(b), int(c)) for a, b, c in (v.split(":") for v in os.environ["FIB_VARIANTS"].split(","))]


def variants(args):
    """يختبر الفريمات وأقل مسافة ستوب. يكتب data/fib_variants.txt"""
    global TF, MIN_STOP
    lines = ["مقارنة نسخ استراتيجية كسر الهيكل + فيبوناتشي (شراء فقط، 20 عملة، خسارة 1$، رسوم 0.1% لكل جهة، هدف 2R)", ""]
    cache = {}
    for tf, ms, bars in VARIANTS:
        TF, MIN_STOP = tf, ms
        rows = []
        for sym in pb.SYMBOLS:
            try:
                key = (tf, sym)
                if key not in cache:
                    cache[key] = get_df(sym, args, bars)
                df = cache[key]
            except Exception as e:
                print(f"تخطي {sym} {tf}: {str(e)[:80]}")
                continue
            for st, reason, px, j in non_overlapping(df, find_setups(df)):
                if reason is None:
                    continue
                q, gross, fees, pnl = pnl_of(st["entry"], st["stop"], px)
                rows.append(dict(symbol=sym, entry_bar=df.index[st["entry_i"]], reason=reason, pnl_usd=pnl,
                                 gross_usd=gross, fees_usd=fees, stop_pct=(st["entry"] - st["stop"]) / st["entry"]))
        t = pd.DataFrame(rows)
        lines.append(f"== فريم {tf} | أقل ستوب {ms:.2%} | الفترة {PERIOD[tf]}")
        if t.empty:
            lines.append("لا صفقات.")
        else:
            lines.append(stats(t, "الكل"))
            days = max((t.entry_bar.max() - t.entry_bar.min()).days, 1)
            by = t.groupby("symbol").pnl_usd.sum()
            lines.append(f"صفقات في اليوم: {len(t) / days:.1f} | متوسط الستوب: {t.stop_pct.mean():.2%}"
                         f" | عملات رابحة: {(by > 0).sum()}/{len(by)}")
            last30 = t[t.entry_bar >= t.entry_bar.max() - pd.Timedelta(days=30)]
            lines.append(stats(last30, "آخر 30 يوم"))
            s = t.sort_values("entry_bar")
            m = len(s) // 2
            lines.append(stats(s.iloc[:m], "النص الأول") + " || " + stats(s.iloc[m:], "النص الثاني"))
        lines.append("")
        print(lines[-4:])
    txt = "\n".join(lines)
    os.makedirs(DATA, exist_ok=True)
    open(os.path.join(DATA, f"{TAG}_variants.txt"), "w").write(txt + "\n")
    print(txt)


def summary():
    if not os.path.exists(TRADES):
        print("لا صفقات مغلقة بعد.")
        return
    print(stats(pd.read_csv(TRADES), "الورقي"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--demo", action="store_true", help="بيانات مصطنعة للاختبار")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--variants", action="store_true", help="مقارنة الفريمات وأقل مسافة ستوب")
    args = ap.parse_args()
    if args.summary:
        return summary()
    if args.variants:
        return variants(args)
    if args.backtest:
        return backtest(args)
    if not args.once:
        ap.error("حدد --once أو --backtest أو --summary")
    cycle(args)


if __name__ == "__main__":
    main()
