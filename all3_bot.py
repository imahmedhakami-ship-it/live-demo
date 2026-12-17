#!/usr/bin/env python3
"""
all3_bot.py - دمج الثلاثة: نمط الفيصل + مناطق العرض والطلب + تتبع الاتجاه، واختباره تاريخيًا

يحتاج في نفس المجلد: faisal_bot.py و zones_bot.py و combo_bot.py

القاعدة: إشارة الفيصل (كما في faisal_bot) لا تُؤخذ إلا إذا وافقت اتجاه السوق (تتبع الاتجاه):
  شراء: المتوسط 50 فوق المتوسط 200 والإغلاق فوق 200 | بيع: العكس تمامًا.
وتُضاف عليها تأكيدات العرض والطلب كما في combo_bot.

الفرضيات (4) + أساس للمقارنة (كل إشارات الفيصل):
  trend                : متوافقة مع الاتجاه فقط
  trend_support        : + النقطة الثانية داخل منطقة طلب/عرض سابقة
  trend_div            : + دايفرجنس RSI
  trend_support_div    : الثلاثة معًا

معيار القبول (مثبّت قبل أي نتيجة)، على الجزء الأخير 30% من التواريخ:
  - >= 30 صفقة، PF صافٍ > 1.3، متوسط R الصافي > 0
  - قيمة p (bootstrap) < 0.0125   (= 0.05 / 4)
  - ربح موجب في 60% فأكثر من الأصول (التي فيها 3 صفقات فأكثر)
  - تفوق PF على الأساس
  - والأهم: يجب أن تتكرر النتيجة على الإطارين (يومي 15 سنة + ساعة 700 يوم). نجاح إطار واحد لا يكفي.
ملاحظة صريحة: أجرينا الآن عشرات الاختبارات على البيانات نفسها، فاحتمال ظهور "ميزة" بالصدفة أعلى من العتبة الاسمية.
لذلك التكرار على الإطارين شرط لا بديل عنه.

أمثلة:
  python all3_bot.py --demo
  python all3_bot.py --yf-list "SPY,QQQ,GC=F,AAPL" --period 15y
  python all3_bot.py --yf-list "BTC-USD,ETH-USD,SPY" --interval 1h --period 700d
  دقائق (يوفر yfinance آخر 60 يومًا فقط لـ5 دقائق): --interval 5m --period 60d
  دقائق من منصة: python all3_bot.py --ccxt bybit --symbols "BTC/USDT,ETH/USDT,SOL/USDT" --tf 5m --bars 50000 --fee-bps 5
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combo_bot as cb   # noqa: E402
import faisal_bot as fb  # noqa: E402
import zones_bot as zb   # noqa: E402

V3 = ["base", "trend", "trend_support", "trend_div", "trend_support_div"]


def tag_trend(df, sigs):
    c = df["close"]
    s50 = c.rolling(50).mean().values
    s200 = c.rolling(200).mean().values
    C = c.values
    for t, s in sigs.items():
        if "tags" not in s or np.isnan(s200[t]):
            s.pop("tags", None)       # بلا بيانات كافية للاتجاه: نستبعد الإشارة من الجميع
            continue
        up = s50[t] > s200[t] and C[t] > s200[t]
        dn = s50[t] < s200[t] and C[t] < s200[t]
        s["tags"]["trend"] = (s["side"] == "long" and up) or (s["side"] == "short" and dn)


V4 = ["base", "ts", "ts_cost", "ts_be", "ts_both"]
VOPTS = {"ts_cost": {"cost": 0.15}, "ts_be": {"be": 0.5}, "ts_both": {"cost": 0.15, "be": 0.5}}


def use_fn4(s):
    t = s["tags"]
    ok = t["trend"] and t["support"]
    return {"base": True, "ts": ok, "ts_cost": ok, "ts_be": ok, "ts_both": ok}


def use_fn(s):
    t = s["tags"]
    tr = t["trend"]
    return {"base": True, "trend": tr, "trend_support": tr and t["support"],
            "trend_div": tr and t["div"], "trend_support_div": tr and t["support"] and t["div"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yf-list")
    ap.add_argument("--period", default="15y")
    ap.add_argument("--interval", default="1d")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--ccxt", help="اسم المنصة (مثل binance أو bybit أو kucoin) لجلب شموع الدقائق للعملات الرقمية")
    ap.add_argument("--symbols", help='مع --ccxt: رموز مفصولة بفاصلة مثل "BTC/USDT,ETH/USDT"')
    ap.add_argument("--tf", default="5m", help="مع --ccxt: الإطار (1m, 5m, 15m)")
    ap.add_argument("--bars", type=int, default=50000, help="مع --ccxt: عدد الشموع لكل رمز")
    ap.add_argument("--fee-bps", type=float, default=10.0)
    d = fb.Config()
    ap.add_argument("--pivot-n", type=int, default=d.pivot_n)
    ap.add_argument("--flex", action="store_true")
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--improved", action="store_true",
                    help="النسخة المحسّنة: ts = اتجاه + منطقة (المرجع)، وعليها فلتر التكلفة (<=0.15R) ونقل الوقف لنقطة الدخول عند +0.5R")
    a = ap.parse_args()
    cfg = fb.Config(pivot_n=a.pivot_n, flex=a.flex, fee_bps=a.fee_bps)

    data = {}
    if a.demo:
        for i in range(12):
            data[f"DEMO{i}"] = zb.demo_asset("random", 700 + i)
    elif a.ccxt:
        if not a.symbols:
            ap.error("مع --ccxt حدد --symbols")
        for s in [x.strip() for x in a.symbols.split(",") if x.strip()]:
            try:
                df = fb.load_ccxt(a.ccxt, s, a.tf, a.bars)
            except Exception as e:
                print(f"تخطي {s}: {e}")
                continue
            if len(df) < 600:
                print(f"تخطي {s}: بيانات قليلة ({len(df)})")
                continue
            print(f"{s}: {len(df)} شمعة")
            data[s] = df
    elif a.yf_list:
        for s in [x.strip() for x in a.yf_list.split(",") if x.strip()]:
            try:
                df = zb.load_yf(s, a.period, a.interval)
            except Exception as e:
                print(f"تخطي {s}: {e}")
                continue
            if len(df) < 600:
                print(f"تخطي {s}: بيانات قليلة ({len(df)})")
                continue
            data[s] = df
    else:
        ap.error("حدد --demo أو --yf-list أو --ccxt")
    if len(data) < 3:
        sys.exit("أحتاج 3 أصول على الأقل")

    tr, nsig = {}, 0
    for s, df in data.items():
        sigs = cb.collect_signals(df, cfg)
        cb.tag_signals(df, sigs, a.fee_bps)
        tag_trend(df, sigs)
        nsig += sum(1 for x in sigs.values() if "tags" in x)
        if a.improved:
            tr[s] = cb.simulate(df, sigs, a.fee_bps, cfg.max_hold, variants=V4, use_fn=use_fn4, vopts=VOPTS)
        else:
            tr[s] = cb.simulate(df, sigs, a.fee_bps, cfg.max_hold, variants=V3, use_fn=use_fn)
    lo = min(df.index[0] for df in data.values())
    hi = max(df.index[-1] for df in data.values())
    cut = lo + (hi - lo) * 0.7
    print(f"الأصول: {len(data)} | إشارات فيصل: {nsig} | من {lo.date()} إلى {hi.date()} | الفاصل 70/30 عند {cut.date()}")
    VV = V4 if a.improved else V3
    res = zb.summarize(tr, cut, alpha=0.0167 if a.improved else 0.0125, variants=VV)
    base_pf = res["ts" if a.improved else "base"]["pf_te"] if res["ts" if a.improved else "base"] else float("nan")
    print(f"\n{'النسخة':<19}{'صفقات(قديم/أخير)':<19}{'PF قديم':<9}{'PF أخير':<9}{'ربح%':<7}{'R صافي':<8}{'R إجمالي':<9}{'p':<8}{'أصول+':<7}الحكم")
    for v in VV:
        r = res[v]
        if r is None:
            print(f"{v:<19}لا صفقات")
            continue
        verdict = r["verdict"]
        if v == "base" or (a.improved and v == "ts"):
            verdict = "(الأساس للمقارنة)" if v == "base" else "(المرجع قبل التحسين)"
        elif r["n_te"] < 30:
            verdict = "عينة صغيرة (<30) - لا دليل"
        elif verdict.startswith("ميزة") and not r["pf_te"] > base_pf:
            verdict = "لا ميزة مثبتة (لم يتفوق على الأساس)"
        elif verdict.startswith("ميزة"):
            verdict = "اجتاز هذا الإطار - يلزم تكراره على الإطار الآخر"
        fr = "-" if np.isnan(r["frac"]) else f"{r['frac']*100:.0f}%"
        print(f"{v:<19}{str(r['n_tr'])+'/'+str(r['n_te']):<19}{r['pf_tr']:<9.2f}{r['pf_te']:<9.2f}"
              f"{r['win_te']*100:<7.1f}{r['mean_net']:<8.3f}{r['mean_gross']:<9.3f}{r['p']:<8.3f}{fr:<7}{verdict}")
    dv = "ts" if a.improved else "trend"
    if a.detail and res[dv]:
        te = res[dv]["df"]
        te = te[te.date >= cut].groupby("sym").net_R.agg(["count", "sum"])
        print(f"\nتفصيل {dv} في الجزء الأخير: صفقات | مجموع R الصافي")
        for s, row in te.iterrows():
            print(f"  {s:<10}{int(row['count']):>4} | {row['sum']:+.1f}")
    print("\nتذكير: اختبار تاريخي وليس نصيحة استثمارية.")


if __name__ == "__main__":
    main()
