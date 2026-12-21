#!/usr/bin/env python3
"""
live_bot.py - تنفيذ تجريبي لبوت الفيصل (نسخة "ts": اتجاه + دعم) على OKX Demo أو باينس testnet - سبوت، شراء فقط، بلا رافعة

الوضع الافتراضي: testnet (حساب تجريبي، أموال وهمية). الهدف منه اختبار السباكة (الأوامر والوقف والسجل) وليس الأرباح،
لأن أسعار testnet ليست أسعار السوق الحقيقية. الإشارات والوقف والهدف تُحسب من بيانات OKX الحقيقية بنفس البوت الورقي.

حدود الأمان (مبرمجة، لا تُتجاوز بالخطأ):
  - مركز واحد مفتوح فقط، ومبلغ الصفقة <= 12 دولارًا (افتراضي 10).
  - سقف خسارة يومي 2 دولار: إذا بلغته يتوقف حتى اليوم التالي (بتوقيت UTC).
  - سقف خسارة كلي 3 دولارات: يتوقف نهائيًا ويحتاج تدخلك (احذف ملف data/live_state.json لإعادة البدء).
  - ملف KILL في المجلد (أنشئ ملفًا اسمه KILL) يوقف البوت فورًا.
  - الوضع الحقيقي يحتاج: --live مع متغير البيئة LIVE_OK=YES، ولا أنصح به قبل نتيجة الاختبار الأمامي.
  - المفاتيح فقط من متغيرات البيئة (من أسرار Colab): OKX_KEY وOKX_SECRET وOKX_PASSPHRASE، أو BINANCE_KEY وBINANCE_SECRET. لا تكتبها في الكود ولا تعطها لأي أحد.
  - باينس تحجب Colab (خطأ 451)، لذا الافتراضي OKX Demo Trading (فلوس وهمية، وأسعاره من السوق الحقيقي).
  - لا سحب: أنشئ مفتاحًا بصلاحية Spot Trading فقط، مع تقييد IP إن أمكن.
البيع على المكشوف غير مدعوم في السبوت، فتُتجاهل إشارات البيع (تقريبًا نصف الإشارات).

أمثلة:
  python live_bot.py --dry-run --once          (بلا مفاتيح ولا أوامر: يطبع ماذا كان سيفعل)
  python live_bot.py --once                    (testnet)
  python live_bot.py --loop                    (دورة كل 15 دقيقة، يتوقف بإغلاق Colab)
المتطلبات: ملفات paper_bot وما يتبعها في المجلد نفسه + pip install ccxt pandas numpy
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import all3_bot as a3          # noqa: E402
import combo_bot as cb         # noqa: E402
import faisal_bot as fb        # noqa: E402
import paper_bot as pb         # noqa: E402

DATA = os.path.join(HERE, "data")
STATE = os.path.join(DATA, "live_state.json")
TRADES = os.path.join(DATA, "live_trades.csv")
KILL = os.path.join(HERE, "KILL")
NOTIONAL_CAP = 12.0
DAILY_LOSS_CAP = 2.0
TOTAL_LOSS_CAP = 3.0
DEMO_NOTIONAL_CAP = 500.0   # على Demo فقط (مال وهمي)؛ الحقيقي يبقى 12 كحد أقصى
FRESH_BARS = 2                 # نقبل إشارات آخر شمعتين فقط
MAX_HOLD = pb.MAX_HOLD
FALLBACK_FEE_RATE = 0.001      # رسوم تقديرية 0.1% لكل جهة (taker في OKX سبوت) إذا لم ترجع المنصة قيمة الرسوم


def cap_for(args):
    return NOTIONAL_CAP if args.live else DEMO_NOTIONAL_CAP


def loss_caps(args):
    """سقوف الخسارة تتناسب مع حجم الصفقة (الأساس: 10 دولار -> يومي 2 وكلي 3)."""
    k = max(1.0, min(args.notional, cap_for(args)) / 10.0)
    return DAILY_LOSS_CAP * k, TOTAL_LOSS_CAP * k


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return dict(position=None, seen=[], day="", day_pnl=0.0, total_pnl=0.0, halted_perm=False)


def save_state(st):
    os.makedirs(DATA, exist_ok=True)
    json.dump(st, open(STATE, "w"), ensure_ascii=False, indent=1)


def log_trade(row):
    """يضيف صفقة للسجل. يعيد كتابة الملف كاملًا حتى تبقى الأعمدة متطابقة إذا أُضيفت أعمدة جديدة (مثل الرسوم)."""
    os.makedirs(DATA, exist_ok=True)
    df = pd.DataFrame([row])
    if os.path.exists(TRADES):
        df = pd.concat([pd.read_csv(TRADES), df], ignore_index=True)
    df.to_csv(TRADES, index=False)


def order_fee_usd(ex, sym, o, price, qty):
    """رسوم الأمر بالدولار من رد المنصة؛ إذا لم تتوفر تُقدَّر بـ FALLBACK_FEE_RATE."""
    fees = o.get("fees") or ([o["fee"]] if o.get("fee") else [])
    base, quote = sym.split("/")
    total, found = 0.0, False
    for f in fees:
        if not f or f.get("cost") is None:
            continue
        cost, cur = abs(float(f["cost"])), f.get("currency")
        if cur == quote:
            total += cost
        elif cur == base:
            total += cost * price
        else:
            continue
        found = True
    if not found:
        total = price * qty * FALLBACK_FEE_RATE
    return total


def make_exchange(args):
    import ccxt
    name = args.exchange.upper()
    key, sec = os.environ.get(f"{name}_KEY"), os.environ.get(f"{name}_SECRET")
    if not key or not sec:
        sys.exit(f"المفاتيح غير موجودة في متغيرات البيئة {name}_KEY و{name}_SECRET.")
    cfg = {"apiKey": key, "secret": sec, "enableRateLimit": True}
    if args.exchange == "okx":
        pw = os.environ.get("OKX_PASSPHRASE")
        if not pw:
            sys.exit("OKX يحتاج أيضًا OKX_PASSPHRASE (عبارة المرور التي اخترتها عند إنشاء المفتاح).")
        cfg["password"] = pw
    ex = getattr(ccxt, args.exchange)(cfg)
    if args.exchange == "okx":
        ex.options["createMarketBuyOrderRequiresPrice"] = False
    if not args.live:
        ex.set_sandbox_mode(True)        # OKX: وضع Demo Trading (ترويسة المحاكاة)، باينس: testnet
    ex.load_markets()
    return ex


def get_df(sym, args):
    if args.demo:
        return pb.demo_df(abs(hash(sym)) % 1000 + 1)
    return fb.load_ccxt(pb.EXCHANGE, sym, pb.TF, pb.BARS)


def fresh_long_signals(df, sym):
    cfg = fb.Config(fee_bps=pb.FEE_BPS, max_hold=MAX_HOLD)
    sigs = cb.collect_signals(df, cfg)
    cb.tag_signals(df, sigs, pb.FEE_BPS)
    a3.tag_trend(df, sigs)
    out = []
    for t, s in sigs.items():
        if "tags" not in s or t < len(df) - FRESH_BARS:
            continue
        if s["side"] != "long" or not (s["tags"]["trend"] and s["tags"]["support"]):
            continue
        ref = float(df["close"].iloc[t])
        if not (s["stop"] < ref < s["target"]):
            continue
        out.append(dict(symbol=sym, signal_time=str(df.index[t]), ref=ref, stop=float(s["stop"]), target=float(s["target"])))
    return out


def place_buy(ex, sym, notional, args):
    if args.dry_run:
        return dict(price=None, qty=None, note="dry-run")
    m = ex.market(sym)
    price = float(ex.fetch_ticker(sym)["last"])
    mn = (m.get("limits", {}).get("cost", {}) or {}).get("min") or 0
    if notional < mn:
        return dict(error=f"المبلغ {notional} أقل من الحد الأدنى للأمر {mn}")
    amount = float(ex.amount_to_precision(sym, notional / price))
    mna = (m.get("limits", {}).get("amount", {}) or {}).get("min") or 0
    if amount < mna:
        return dict(error=f"الكمية {amount} أقل من الحد الأدنى {mna}")
    params = {"tgtCcy": "base_ccy"} if args.exchange == "okx" else {}
    o = ex.create_order(sym, "market", "buy", amount, None, params)
    if not o.get("average") or not (o.get("fee") or o.get("fees")):
        time.sleep(1.5)
        o = ex.fetch_order(o["id"], sym)
    px, q = float(o.get("average") or price), float(o.get("filled") or amount)
    return dict(price=px, qty=q, fee=order_fee_usd(ex, sym, o, px, q), id=o["id"])


def place_sell(ex, sym, qty, args):
    if args.dry_run:
        return dict(price=None, qty=qty, note="dry-run")
    base = sym.split("/")[0]
    free = float(ex.fetch_balance()["free"].get(base, 0))
    amt = float(ex.amount_to_precision(sym, min(qty, free)))
    if amt <= 0:
        return dict(error="لا رصيد للبيع")
    o = ex.create_order(sym, "market", "sell", amt)
    if not o.get("average") or not (o.get("fee") or o.get("fees")):
        time.sleep(1.5)
        o = ex.fetch_order(o["id"], sym)
    px, q = float(o.get("average") or ex.fetch_ticker(sym)["last"]), float(o.get("filled") or amt)
    return dict(price=px, qty=q, fee=order_fee_usd(ex, sym, o, px, q), id=o["id"])


def manage_position(ex, st, args):
    p = st["position"]
    df = get_df(p["symbol"], args)
    entry_t = pd.Timestamp(p["entry_ref_time"])
    bars = df[df.index > entry_t]
    reason = None
    for ts, r in bars.iterrows():
        if r["low"] <= p["stop"]:
            reason = "stop"
            break
        if r["high"] >= p["target"]:
            reason = "target"
            break
    if reason is None and len(bars) >= MAX_HOLD:
        reason = "timeout"
    if reason is None:
        print(f"المركز مفتوح: {p['symbol']} | شموع منذ الدخول {len(bars)}")
        return
    res = place_sell(ex, p["symbol"], p["qty"], args)
    if "error" in res:
        print("خطأ في البيع:", res["error"])
        return
    px = res["price"]
    if px:
        sold = res.get("qty") or p["qty"]
        gross = (px - p["fill"]) * sold
        fee_in = p.get("fee_in", p["fill"] * p["qty"] * FALLBACK_FEE_RATE)
        fees = fee_in + (res.get("fee") or 0.0)
    else:
        gross, fees = 0.0, 0.0
    pnl = gross - fees            # الربح الصافي بعد رسوم الدخول والخروج
    st["day_pnl"] += pnl
    st["total_pnl"] += pnl
    log_trade(dict(symbol=p["symbol"], entry_time=p["entry_time"], entry=p["fill"], exit_time=str(utcnow()), exit=px,
                   qty=p["qty"], pnl_usd=round(pnl, 4), reason=reason, mode="live" if args.live else "testnet",
                   gross_usd=round(gross, 4), fees_usd=round(fees, 4)))
    print(f"أُغلق {p['symbol']} ({reason}) | قبل الرسوم {gross:+.4f} | الرسوم {fees:.4f} | الصافي {pnl:+.4f} دولار"
          f" | اليوم {st['day_pnl']:+.2f} | الكلي {st['total_pnl']:+.2f}")
    st["position"] = None


def cycle(ex, args):
    if os.path.exists(KILL):
        print("ملف KILL موجود: التوقف.")
        return False
    st = load_state()
    today = str(utcnow().date())
    if st["day"] != today:
        st["day"], st["day_pnl"] = today, 0.0
    if st["halted_perm"] or st["total_pnl"] <= -loss_caps(args)[1]:
        st["halted_perm"] = True
        save_state(st)
        print("توقف نهائي: بلغت الخسارة الكلية السقف. احذف data/live_state.json بقرار منك لإعادة البدء.")
        return False
    if st["position"]:
        manage_position(ex, st, args)
    if not st["position"]:
        if st["day_pnl"] <= -loss_caps(args)[0]:
            print("سقف الخسارة اليومي مبلوغ: لا صفقات جديدة اليوم.")
        else:
            cands = []
            for sym in pb.SYMBOLS:
                try:
                    cands += fresh_long_signals(get_df(sym, args), sym)
                except Exception as e:
                    print(f"تخطي {sym}: {str(e)[:80]}")
            cands = [c for c in cands if f"{c['symbol']}|{c['signal_time']}" not in st["seen"]]
            if cands:
                c = sorted(cands, key=lambda x: x["signal_time"])[-1]
                st["seen"] = (st["seen"] + [f"{x['symbol']}|{x['signal_time']}" for x in cands])[-500:]
                notional = min(args.notional, cap_for(args))
                res = place_buy(ex, c["symbol"], notional, args)
                if "error" in res:
                    print("لم يُنفَّذ الشراء:", res["error"])
                elif args.dry_run:
                    print(f"[dry-run] كان سيشتري {c['symbol']} بمبلغ {notional} | وقف {c['stop']:.6g} هدف {c['target']:.6g}")
                else:
                    st["position"] = dict(symbol=c["symbol"], qty=res["qty"], fill=res["price"], fee_in=res["fee"],
                                          stop=c["stop"], target=c["target"],
                                          entry_ref_time=c["signal_time"], entry_time=str(utcnow()))
                    print(f"اشترى {c['symbol']} {res['qty']} بسعر {res['price']} | وقف {c['stop']:.6g} هدف {c['target']:.6g}")
            else:
                print("لا إشارة شراء جديدة (ts) الآن.")
    save_state(st)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="بلا مفاتيح ولا أوامر")
    ap.add_argument("--demo", action="store_true", help="بيانات مصطنعة للاختبار")
    ap.add_argument("--live", action="store_true", help="حقيقي (خطر): يتطلب LIVE_OK=YES")
    ap.add_argument("--notional", type=float, default=10.0)
    ap.add_argument("--selftest", action="store_true", help="اختبار سباكة فوري: شراء ثم بيع مبلغ صغير على Demo فقط")
    ap.add_argument("--exchange", choices=["okx", "binance"], default="okx", help="okx = Demo Trading (يعمل من Colab)")
    args = ap.parse_args()
    if args.live and os.environ.get("LIVE_OK") != "YES":
        sys.exit("الوضع الحقيقي مغلق. لا تفعّله قبل نتيجة الاختبار الأمامي وقرار واعٍ منك.")
    if args.selftest:
        if args.live or args.dry_run:
            sys.exit("--selftest يعمل على Demo فقط.")
        ex = make_exchange(args)
        sym = "BTC/USDT"
        print("اختبار سباكة على Demo: شراء ثم بيع", min(args.notional, cap_for(args)), "USDT من", sym)
        b = place_buy(ex, sym, min(args.notional, cap_for(args)), args)
        print("الشراء:", b)
        if "error" in b:
            return
        time.sleep(3)
        sl = place_sell(ex, sym, b["qty"], args)
        print("البيع:", sl)
        if "error" not in sl and b.get("price") and sl.get("price"):
            print(f"فرق السعر بين الشراء والبيع: {(sl['price']/b['price']-1)*100:+.3f}% (فرق السعر فقط؛ الرسوم تُخصم منفصلة، راجعها في تفاصيل الأمر)")
        print("راجع سجل الأوامر في OKX Demo: يجب أن ترى أمرين (شراء وبيع).")
        return
    if not (args.once or args.loop):
        ap.error("حدد --once أو --loop أو --selftest")
    ex = None if args.dry_run else make_exchange(args)
    print(f"الوضع: {'dry-run' if args.dry_run else ('حقيقي' if args.live else 'testnet')} | مبلغ الصفقة {min(args.notional, cap_for(args))}")
    while True:
        ok = cycle(ex, args)
        if args.once or not ok:
            break
        now = utcnow()
        wait = 900 - (now.minute % 15) * 60 - now.second + 30
        print(f"الدورة القادمة بعد {wait // 60} دقيقة")
        time.sleep(wait)


if __name__ == "__main__":
    main()
