#!/usr/bin/env python3
"""
breakout_live.py - استراتيجية الاختراق ثم إعادة الاختبار (breakout_bot) على OKX Demo Trading (testnet) بأوامر فعلية بفلوس وهمية.

نفس قواعد breakout_bot بالضبط (فريم الساعة، هدف 3R، الستوب تحت قاع إعادة الاختبار ناقص ربع ATR)، مع:
  - عملات أكثر: قائمة WIDE (~84 عملة: 20 كبيرة + 64 متوسطة وصغيرة). أي عملة مو موجودة أو مو مفعّلة في OKX تُتخطى تلقائيًا.
  - أكثر من صفقة مفتوحة في نفس الوقت (حد أقصى MAX_OPEN)، صفقة وحدة لكل عملة.
  - الدخول: لما تتأكد شمعة الانعكاس (آخر شمعة ساعة مكتملة)، نشتري Market فورًا. الستوب ثابت،
    والهدف يُعاد حسابه من سعر التنفيذ الفعلي = الدخول + 3 × (الدخول - الستوب).
  - الحجم: الخسارة عند الستوب = RISK_USD (1$)، وحد أقصى 500$ للصفقة.
  - الخروج: كل تشغيل (كل 15 دقيقة) نشيك السعر الحالي وشموع الساعة منذ الدخول؛ إذا لمس الستوب أو الهدف نبيع Market.
    خروج بعد 60 شمعة ساعة.
  - ما ندخل عملة فيها صفقة مفتوحة لبوت الفيصل (live_bot) على نفس الحساب، وكل بوت يبيع كميته بس.
  - الربح الصافي بعد الرسوم الفعلية من رد المنصة.
  - أمان: يشتغل على Demo فقط (لا يوجد خيار حقيقي في هذا الملف). ملف KILL_BREAKOUT_LIVE يوقفه.

الاستخدام:
  python breakout_live.py --once           (من GitHub Actions، يحتاج OKX_KEY/OKX_SECRET/OKX_PASSPHRASE لحساب Demo)
  python breakout_live.py --once --dry-run (بدون مفاتيح وبدون أوامر، للتجربة)
  python breakout_live.py --summary
"""
import argparse
import json
import os
import sys
import types

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import breakout_bot as bb      # noqa: E402
import faisal_bot as fb        # noqa: E402
import live_bot as lb          # noqa: E402
import paper_bot as pb         # noqa: E402

DATA = os.path.join(HERE, "data")
STATE = os.path.join(DATA, "breakout_live_state.json")
TRADES = os.path.join(DATA, "breakout_live_trades.csv")
LIVE_STATE = os.path.join(DATA, "live_state.json")
KILL = os.path.join(HERE, "KILL_BREAKOUT_LIVE")
TF, BARS = "1h", 600
RISK_USD, MAX_NOTIONAL, MAX_OPEN = 1.0, 500.0, 10
R_TARGET = 3.0
BIG = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT", "DOGE/USDT", "ADA/USDT", "TRX/USDT",
       "LINK/USDT", "AVAX/USDT", "TON/USDT", "XLM/USDT", "SUI/USDT", "HBAR/USDT", "BCH/USDT", "LTC/USDT",
       "DOT/USDT", "SHIB/USDT", "UNI/USDT", "NEAR/USDT"]          # عملات كبيرة
SMALL = ["APT/USDT", "ARB/USDT", "OP/USDT", "INJ/USDT", "FIL/USDT", "ETC/USDT", "AAVE/USDT", "ATOM/USDT",
         "ICP/USDT", "PEPE/USDT", "WIF/USDT", "BONK/USDT", "RENDER/USDT", "FET/USDT", "GRT/USDT", "SAND/USDT",
         "MANA/USDT", "AXS/USDT", "CRV/USDT", "LDO/USDT", "STX/USDT", "IMX/USDT", "TIA/USDT", "SEI/USDT",
         "JUP/USDT", "ALGO/USDT", "POL/USDT", "ENS/USDT", "OKB/USDT", "MKR/USDT", "COMP/USDT", "SNX/USDT",
         "YFI/USDT", "SUSHI/USDT", "1INCH/USDT", "DYDX/USDT", "GMX/USDT", "PENDLE/USDT", "ENA/USDT", "ETHFI/USDT",
         "STRK/USDT", "ZK/USDT", "ORDI/USDT", "FLOKI/USDT", "NOT/USDT", "PYTH/USDT", "JTO/USDT", "ONDO/USDT",
         "GALA/USDT", "APE/USDT", "CHZ/USDT", "THETA/USDT", "EGLD/USDT", "KSM/USDT", "ZIL/USDT", "IOTA/USDT",
         "NEO/USDT", "CFX/USDT", "MINA/USDT", "FLOW/USDT", "BLUR/USDT", "WLD/USDT", "AR/USDT", "MEME/USDT"]  # متوسطة وصغيرة
WIDE = BIG + SMALL     # ~84 عملة؛ اللي مو موجودة في OKX تُتخطى تلقائيًا


def tier(sym):
    return "كبيرة" if sym in BIG else "صغيرة"


def utcnow():
    return pd.Timestamp.now("UTC").tz_localize(None).floor("s")


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return dict(start=str(utcnow()), open={}, seen=[], total_pnl=0.0, trades=0, skipped_symbols=[])


def save_state(st):
    os.makedirs(DATA, exist_ok=True)
    json.dump(st, open(STATE, "w"), ensure_ascii=False, indent=1)


def log_trade(row):
    os.makedirs(DATA, exist_ok=True)
    df = pd.DataFrame([row])
    if os.path.exists(TRADES):
        df = pd.concat([pd.read_csv(TRADES), df], ignore_index=True)
    df.to_csv(TRADES, index=False)


def fresh_setups(df):
    """إعدادات تأكدت شمعة انعكاسها على آخر شمعة مكتملة (الدخول الآن)."""
    nxt = df.index[-1] + pd.Timedelta(TF)
    last = df.iloc[-1]
    ext = pd.concat([df, pd.DataFrame([dict(open=last.close, high=last.close, low=last.close, close=last.close,
                                            volume=0.0)], index=[nxt])])
    return [s for s in bb.find_setups(ext, R_TARGET) if s["entry_i"] == len(df)]


def exit_reason(df, p, last_px):
    bars = df[df.index >= pd.Timestamp(p["entry_bar"])]
    for _, r in bars.iterrows():
        if r["low"] <= p["stop"]:
            return "stop"
        if r["high"] >= p["target"]:
            return "target"
    if last_px is not None:
        if last_px <= p["stop"]:
            return "stop"
        if last_px >= p["target"]:
            return "target"
    if len(bars) >= bb.MAX_HOLD:
        return "timeout"
    return None


def live_bot_symbol():
    try:
        p = json.load(open(LIVE_STATE)).get("position")
        return p and p.get("symbol")
    except Exception:
        return None


def run(args):
    if os.path.exists(KILL):
        print("ملف KILL_BREAKOUT_LIVE موجود: التوقف.")
        return
    largs = types.SimpleNamespace(exchange="okx", live=False, dry_run=args.dry_run, demo=False)
    ex = None if args.dry_run else lb.make_exchange(largs)
    st = load_state()
    if ex is not None:
        mk = ex.markets
        syms = [s for s in WIDE if s in mk and mk[s].get("spot") and mk[s].get("active", True) is not False]
        st["skipped_symbols"] = [s for s in WIDE if s not in syms]
    else:
        syms = list(WIDE)
    print(f"عملات مفعلة: {len(syms)} | متخطاة: {st.get('skipped_symbols')}")

    # 1) إدارة الصفقات المفتوحة
    for sym, p in list(st["open"].items()):
        try:
            df = fb.load_ccxt(pb.EXCHANGE, sym, TF, 120)
            last_px = float(ex.fetch_ticker(sym)["last"]) if ex else None
        except Exception as e:
            print(f"تعذر تحديث {sym}: {str(e)[:80]}")
            continue
        reason = exit_reason(df, p, last_px)
        if reason is None:
            continue
        res = lb.place_sell(ex, sym, p["qty"], largs)
        if res.get("error"):
            print(f"فشل بيع {sym}: {res['error']}")
            continue
        px = res["price"] or last_px or p["fill"]
        sold = res.get("qty") or p["qty"]
        gross = (px - p["fill"]) * sold
        fees = p.get("fee_in", 0.0) + (res.get("fee") or 0.0)
        pnl = gross - fees
        st["total_pnl"] += pnl
        st["trades"] += 1
        log_trade(dict(symbol=sym, breakout_time=p["breakout_time"], entry_time=p["entry_time"], entry=p["fill"],
                       stop=p["stop"], target=p["target"], exit_time=str(utcnow()), exit=px, qty=sold,
                       notional=round(p["fill"] * p["qty"], 2), gross_usd=round(gross, 4), fees_usd=round(fees, 4),
                       pnl_usd=round(pnl, 4), r_multiple=round(pnl / RISK_USD, 3), reason=reason, mode="testnet",
                       tier=tier(sym)))
        print(f"أُغلق {sym} ({reason}) | صافي {pnl:+.4f}$ | الكلي {st['total_pnl']:+.2f}$ بعد {st['trades']} صفقة")
        del st["open"][sym]

    # 2) صفقات جديدة
    busy = live_bot_symbol()
    for sym in syms:
        if len(st["open"]) >= MAX_OPEN:
            break
        if sym in st["open"] or sym == busy:
            continue
        try:
            df = fb.load_ccxt(pb.EXCHANGE, sym, TF, BARS)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
            continue
        for s in fresh_setups(df):
            key = f"{sym}|{s['confirm_time']}"
            if key in st["seen"]:
                continue
            st["seen"] = (st["seen"] + [key])[-3000:]
            stop = s["stop"]
            px = float(ex.fetch_ticker(sym)["last"]) if ex else float(df["close"].iloc[-1])
            if px <= stop:
                print(f"تخطي {sym}: السعر الحالي {px} تحت الستوب {stop}")
                continue
            notional = min(RISK_USD / (px - stop) * px, MAX_NOTIONAL)
            res = lb.place_buy(ex, sym, notional, largs)
            if res.get("error"):
                print(f"فشل شراء {sym}: {res['error']}")
                continue
            fill = res["price"] or px
            qty = res["qty"] or notional / px
            if fill <= stop:                       # تنفيذ تحت الستوب: نطلع فورًا
                lb.place_sell(ex, sym, qty, largs)
                print(f"{sym}: التنفيذ {fill} تحت الستوب، بيع فوري")
                continue
            st["open"][sym] = dict(fill=fill, qty=qty, fee_in=res.get("fee") or 0.0, stop=stop,
                                   target=fill + R_TARGET * (fill - stop), entry_bar=str(df.index[-1] + pd.Timedelta(TF)),
                                   entry_time=str(utcnow()), breakout_time=s["breakout_time"])
            print(f"دخول {sym} بسعر {fill:.6g} | كمية {qty:.6g} (~{fill * qty:.2f}$) | ستوب {stop:.6g}"
                  f" | هدف {st['open'][sym]['target']:.6g}")
            break
    print(f"صفقات مفتوحة: {len(st['open'])} | مغلقة: {st['trades']} | الصافي: {st['total_pnl']:+.2f}$")
    save_state(st)


def backtest_wide():
    """اختبار تاريخي لنفس الاستراتيجية على قائمة العملات الواسعة (فريم الساعة، ~8 شهور، هدف 3R)، مع فصل الكبيرة عن الصغيرة."""
    rows, persym = [], {}
    for sym in WIDE:
        try:
            df = fb.load_ccxt(pb.EXCHANGE, sym, TF, 6000)
        except Exception as e:
            print(f"تخطي {sym}: {str(e)[:80]}")
            continue
        if len(df) < 400:
            print(f"تخطي {sym}: بيانات قليلة")
            continue
        r = bb.bt_rows(df, bb.CRYPTO_FEE, R_TARGET)
        for x in r:
            x["tier"] = tier(sym)
        rows += r
        persym[sym] = sum(x["pnl"] for x in r)
    t = pd.DataFrame(rows)
    ps = pd.Series(persym)
    L = [f"اختبار تاريخي للعملات الواسعة: {len(persym)} عملة، فريم الساعة، ~8 شهور، هدف 3R، رسوم 0.1%، خسارة 1$ للصفقة", ""]
    L.append("الكل: " + bb.stats(t))
    if not t.empty:
        t = t.sort_values("time")
        m = len(t) // 2
        L.append("النص الأول: " + bb.stats(t.iloc[:m]))
        L.append("النص الثاني: " + bb.stats(t.iloc[m:]))
        for tr in ("كبيرة", "صغيرة"):
            g = t[t.tier == tr]
            p = ps[[k for k in ps.index if tier(k) == tr]]
            L.append(f"العملات ال{tr} ({len(p)}): " + bb.stats(g) + f" | رابحة: {(p > 0).sum()}/{len(p)}")
        days = max((t.time.max() - t.time.min()).days, 1)
        L.append(f"صفقات في اليوم: {len(t) / days:.1f}")
    L.append(f"عملات رابحة: {(ps > 0).sum()}/{len(ps)}")
    L.append("أفضل 10: " + ", ".join(f"{k.split('/')[0]} {v:+.2f}" for k, v in ps.sort_values(ascending=False).head(10).items()))
    L.append("أسوأ 10: " + ", ".join(f"{k.split('/')[0]} {v:+.2f}" for k, v in ps.sort_values().head(10).items()))
    txt = "\n".join(L)
    os.makedirs(DATA, exist_ok=True)
    open(os.path.join(DATA, "breakout_wide_backtest.txt"), "w").write(txt + "\n")
    print(txt)


def summary():
    if not os.path.exists(TRADES):
        print("لا صفقات مغلقة بعد.")
        return
    t = pd.read_csv(TRADES).rename(columns={"pnl_usd": "pnl", "gross_usd": "gross", "fees_usd": "fees"})
    print(bb.stats(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--backtest-wide", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    if a.backtest_wide:
        return backtest_wide()
    if not a.once:
        ap.error("حدد --once أو --summary")
    run(a)


if __name__ == "__main__":
    main()
