#!/usr/bin/env python3
"""
paper_bot.py - تداول ورقي (بلا مال وبلا مفاتيح) لإعداد "ts": إشارة نمط الفيصل + اتجاه (MA50/200) + منطقة طلب/عرض داعمة

القواعد مثبتة هنا ولا تُعدَّل أثناء التجربة (حتى لا ننتقي بعد رؤية النتائج):
  - المنصة: OKX، الإطار: 15 دقيقة، العمولة: 5bp لكل جهة
  - الإشارة: faisal_bot بالإعداد الافتراضي، الدخول عند افتتاح الشمعة التالية، الوقف والهدف كما في faisal_bot
  - نسخة ts = (متوافقة مع الاتجاه) و(النقطة الثانية داخل منطقة سابقة). نسجّل كل الإشارات مع علاماتها لنقارن بالأساس.

كل تشغيل: يجلب أحدث الشموع، يسجل الإشارات الجديدة (التي تبدأ بعد لحظة بدء التجربة فقط) في data/ledger.csv،
ويحدّث نتائج الصفقات المفتوحة. ثم --summary يحسب الإحصاءات بالمعيار المثبّت:
  بعد 300 صفقة مغلقة فأكثر لنسخة ts: PF صافٍ > 1.3، ومتوسط R > 0، وp < 0.0167، وربح في 60% فأكثر من الرموز.

الاستخدام:
  python paper_bot.py            # جلب وتسجيل وتحديث
  python paper_bot.py --summary  # يكتب data/summary.txt ويطبعه
  python paper_bot.py --demo --upto 3000 --start-iso 2026-01-01T00:00:00   # للاختبار فقط
المتطلبات: pip install pandas numpy ccxt
"""
import argparse
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import all3_bot as a3    # noqa: E402
import combo_bot as cb   # noqa: E402
import faisal_bot as fb  # noqa: E402
import zones_bot as zb   # noqa: E402

EXCHANGE = "okx"
TF = "15m"
FEE_BPS = 5.0
BARS = int(os.environ.get("PAPER_BARS", 3000))      # ~31 يومًا: يكفي لحساب MA200 والمناطق
MAX_HOLD = 100
SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT", "ADA/USDT", "LINK/USDT", "AVAX/USDT",
           "LTC/USDT", "DOT/USDT", "UNI/USDT", "APT/USDT", "ARB/USDT", "OP/USDT", "INJ/USDT", "FIL/USDT",
           "ETC/USDT", "AAVE/USDT", "SUI/USDT", "HBAR/USDT"]
DATA = os.path.join(HERE, "data")
LEDGER = os.path.join(DATA, "ledger.csv")
START = os.path.join(DATA, "start.txt")
COLS = ["symbol", "signal_time", "side", "stop", "target", "trend", "support", "div", "status",
        "entry_time", "entry_price", "exit_time", "exit_price", "gross_R", "net_R", "reason"]
MIN_TRADES, PF_MIN, ALPHA, FRAC_MIN = 300, 1.3, 0.0167, 0.6


def get_start(override=None):
    os.makedirs(DATA, exist_ok=True)
    if override:
        return pd.Timestamp(override)
    if os.path.exists(START):
        return pd.Timestamp(open(START).read().strip())
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    open(START, "w").write(now.isoformat())
    return pd.Timestamp(now)


def replay(row, df, pos_of):
    """يعيد تشغيل صفقة واحدة من لحظة الإشارة على الشموع المتاحة (حتمي: نفس النتيجة كلما أعدناه)."""
    t = pos_of.get(pd.Timestamp(row["signal_time"]))
    if t is None:
        return dict(status="stale")
    j0 = t + 1
    if j0 >= len(df):
        return dict(status="pending")
    O, H, L, C = (df[k].values for k in ("open", "high", "low", "close"))
    d = 1 if row["side"] == "long" else -1
    e, stop, tgt = O[j0], float(row["stop"]), float(row["target"])
    ok = (stop < e < tgt) if d == 1 else (tgt < e < stop)
    out = dict(entry_time=df.index[j0], entry_price=e)
    if not ok:
        return dict(out, status="skipped")
    risk = abs(e - stop)
    fee = FEE_BPS / 1e4
    for j in range(j0, len(df)):
        px = reason = None
        if (d == 1 and L[j] <= stop) or (d == -1 and H[j] >= stop):
            px, reason = (min(stop, O[j]) if d == 1 else max(stop, O[j])), "stop"
        elif (d == 1 and H[j] >= tgt) or (d == -1 and L[j] <= tgt):
            px, reason = (max(tgt, O[j]) if d == 1 else min(tgt, O[j])), "target"
        elif j - j0 >= MAX_HOLD:
            px, reason = C[j], "timeout"
        if px is not None:
            g = d * (px - e) / risk
            return dict(out, status="closed", exit_time=df.index[j], exit_price=px, gross_R=g,
                        net_R=g - 2 * fee * e / risk, reason=reason)
    return dict(out, status="open")


def demo_df(seed, n=6000):
    d = zb.demo_asset("random", seed, n=n)
    d.index = pd.date_range("2026-01-01", periods=n, freq="15min")
    return d


def run(args):
    start = get_start(args.start_iso)
    led = pd.read_csv(LEDGER) if os.path.exists(LEDGER) else pd.DataFrame(columns=COLS)
    led = led.astype(object)
    keys = set(zip(led.symbol, led.signal_time.astype(str)))
    cfg = fb.Config(fee_bps=FEE_BPS, max_hold=MAX_HOLD)
    new_rows = []
    for k, sym in enumerate(SYMBOLS):
        try:
            if args.demo:
                df = demo_df(1000 + k).iloc[:args.upto]
                df = df.iloc[-BARS:]
            else:
                df = fb.load_ccxt(EXCHANGE, sym, TF, BARS)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:120]}")
            continue
        if len(df) < 600:
            print(f"تخطي {sym}: بيانات قليلة")
            continue
        sigs = cb.collect_signals(df, cfg)
        cb.tag_signals(df, sigs, FEE_BPS)
        a3.tag_trend(df, sigs)
        for t, s in sigs.items():
            if "tags" not in s:
                continue
            st = df.index[t]
            if st < start or (sym, str(st)) in keys:
                continue
            tg = s["tags"]
            new_rows.append(dict(symbol=sym, signal_time=st, side=s["side"], stop=s["stop"], target=s["target"],
                                 trend=bool(tg["trend"]), support=bool(tg["support"]), div=bool(tg["div"]),
                                 status="pending"))
        pos_of = {ts: i for i, ts in enumerate(df.index)}
        mask = (led.symbol == sym) & led.status.isin(["pending", "open"])
        for i in led.index[mask]:
            res = replay(led.loc[i], df, pos_of)
            for c, v in res.items():
                led.loc[i, c] = v
        for r in new_rows:
            if r["symbol"] == sym and r["status"] == "pending":
                r.update(replay(r, df, pos_of))
    if new_rows:
        led = pd.concat([led, pd.DataFrame(new_rows)], ignore_index=True)
    led = led.reindex(columns=COLS)
    led.to_csv(LEDGER, index=False)
    print(f"السجل: {len(led)} إشارة | جديدة هذا التشغيل: {len(new_rows)} | البدء: {start}")


def summarize():
    if not os.path.exists(LEDGER):
        print("لا يوجد سجل بعد.")
        return
    led = pd.read_csv(LEDGER, parse_dates=["signal_time", "entry_time", "exit_time"])
    start = pd.Timestamp(open(START).read().strip()) if os.path.exists(START) else led.signal_time.min()
    days = max((pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)) - start).days, 1)
    lines = [f"تجربة تداول ورقي منذ {start} ({days} يومًا) | إشارات مسجلة: {len(led)} | "
             f"مفتوحة/معلقة: {int(led.status.isin(['open', 'pending']).sum())}"]
    sets = {"base (كل الإشارات)": led, "ts (اتجاه + منطقة)": led[led.trend & led.support]}
    ts_res = None
    for name, d in sets.items():
        d = d[d.status == "closed"].sort_values("entry_time")
        keep = []                      # مركز واحد لكل رمز في نفس الوقت (كما في الاختبار التاريخي)
        last_exit = {}
        for i, r in d.iterrows():
            if r.symbol in last_exit and r.entry_time < last_exit[r.symbol]:
                continue
            last_exit[r.symbol] = r.exit_time
            keep.append(i)
        d = d.loc[keep]
        n = len(d)
        if n == 0:
            lines.append(f"{name}: لا صفقات مغلقة بعد")
            continue
        pf = zb.pf(d.net_R)
        per = d.groupby("symbol").net_R.agg(["count", "sum"])
        per = per[per["count"] >= 3]
        frac = float((per["sum"] > 0).mean()) if len(per) else float("nan")
        p = zb.boot_p(d.net_R.values)
        lines.append(f"{name}: صفقات={n} ({n / days:.1f}/يوم) ربح={(d.net_R > 0).mean() * 100:.1f}% "
                     f"R صافي={d.net_R.mean():+.3f} R إجمالي={d.gross_R.mean():+.3f} PF={pf:.2f} p={p:.3f} "
                     f"رموز رابحة={'-' if np.isnan(frac) else format(frac * 100, '.0f') + '%'}")
        if name.startswith("ts"):
            ts_res = (n, pf, d.net_R.mean(), p, frac)
    if ts_res:
        n, pf, m, p, frac = ts_res
        if n < MIN_TRADES:
            v = f"جارٍ جمع العينة: {n}/{MIN_TRADES} صفقة. لا حكم قبل ذلك."
        elif pf > PF_MIN and m > 0 and p < ALPHA and frac >= FRAC_MIN:
            v = "اجتاز المعيار على بيانات جديدة - يستحق مزيدًا من المتابعة (ليس ضمانًا)."
        else:
            v = "لم يجتز المعيار المثبّت - لا ميزة مثبتة."
        lines.append(f"الحكم: {v}")
    lines.append("تذكير: تداول ورقي وليس نصيحة استثمارية.")
    txt = "\n".join(lines)
    open(os.path.join(DATA, "summary.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--upto", type=int, default=6000)
    ap.add_argument("--start-iso")
    a = ap.parse_args()
    if a.summary:
        summarize()
    else:
        run(a)
