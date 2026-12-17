#!/usr/bin/env python3
"""
combo_bot.py - دمج نمط الفيصل مع مناطق العرض والطلب واختباره تاريخيًا على عدة أصول معًا

يحتاج وجود faisal_bot.py و zones_bot.py في نفس المجلد.

الفكرة (كما في الدرسين): نمط الفيصل يعطي الإشارة (اختراق خط العنق)، ومناطق العرض والطلب والدايفرجنس تؤكدها.
إشارة الفيصل والوقف والهدف كما في faisal_bot (القاعدة الافتراضية)، والتنفيذ عند افتتاح الشمعة التالية.

الاختبارات (الأساس للمقارنة فقط + 5 فرضيات):
  base          : كل إشارات الفيصل (الأساس، ليس فرضية)
  support       : النقطة الثانية للنمط (القاع/القمة الثانية) داخل منطقة طلب/عرض موجودة قبل تكوّنها (بهامش 0.5 ATR)
  trunc         : كل الإشارات لكن الهدف = الأقرب بين هدف الفيصل وأقرب منطقة معاكسة (RR >= 1)
  support_trunc : الاثنان معًا
  div           : دايفرجنس RSI عادي بين النقطتين الأولى والثانية (السعر الثاني لا يتجاوز الأول بأكثر من 1% والـRSI أفضل)
  support_div   : منطقة + دايفرجنس

معيار القبول (مثبّت قبل أي نتيجة)، على الجزء الأخير 30% من التواريخ، لكل فرضية:
  - >= 30 صفقة (وإلا فالنتيجة "عينة صغيرة" ولا تُعدّ دليلًا)
  - PF صافٍ > 1.3 ومتوسط R الصافي > 0
  - قيمة p (bootstrap) < 0.01   (= 0.05 / 5 فرضيات)
  - ربح موجب في 60% فأكثر من الأصول (التي فيها 3 صفقات فأكثر)
  - ويجب أن يتفوق PF على نسخة base

أمثلة:
  python combo_bot.py --demo
  python combo_bot.py --yf-list "SPY,QQQ,GC=F,AAPL,1211.SR" --period 15y
  python combo_bot.py --yf-list "BTC-USD,ETH-USD,SPY,GLD" --interval 1h --period 700d --pivot-n 5
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faisal_bot as fb   # noqa: E402
import zones_bot as zb    # noqa: E402

CV = ["base", "support", "trunc", "support_trunc", "div", "support_div"]
HYP = CV[1:]
MIN_RR_T = 1.0


def collect_signals(df, cfg):
    eng = fb.Engine(df, cfg)
    sigs = {}
    for i in range(len(df)):
        s = eng.process_bar(i)
        if s:
            sigs[i] = s
    return sigs


def tag_signals(df, sigs, fee_bps):
    """يشغّل محرك المناطق ويُلحق بكل إشارة فيصل: وجود منطقة داعمة، أقرب منطقة معاكسة، الدايفرجنس."""
    rs = zb.rsi(df["close"]).values
    C = df["close"].values
    reg = {}                    # id(zone) -> zone مع born/died
    def on_bar(t, zones, a):
        cur = {id(z) for z in zones}
        for z in zones:
            if id(z) not in reg:
                z["_died"] = None
                reg[id(z)] = z
        for k, z in reg.items():
            if z["_died"] is None and k not in cur:
                z["_died"] = t
        s = sigs.get(t)
        if not s:
            return
        pts = s["points"]
        first, second = pts[0], pts[2]
        long = s["side"] == "long"
        want = "D" if long else "S"
        sup = False
        for z in reg.values():
            if z["kind"] != want or z["born"] > second[0]:
                continue
            if z["_died"] is not None and z["_died"] <= second[0]:
                continue
            if z["lo"] - 0.5 * a <= second[2] <= z["hi"] + 0.5 * a:
                sup = True
                break
        if long:
            o = [z["lo"] for z in zones if z["kind"] == "S" and z["lo"] > C[t]]
            opp = min(o) if o else None
            div = second[2] <= first[2] * 1.01 and rs[second[0]] > rs[first[0]]
        else:
            o = [z["hi"] for z in zones if z["kind"] == "D" and z["hi"] < C[t]]
            opp = max(o) if o else None
            div = second[2] >= first[2] * 0.99 and rs[second[0]] < rs[first[0]]
        s["tags"] = dict(support=bool(sup), div=bool(div), opp=opp)
    zb.backtest(df, fee_bps, on_bar=on_bar)


def simulate(df, sigs, fee_bps, max_hold, variants=None, use_fn=None, vopts=None):
    """vopts: {نسخة: {'cost': أقصى تكلفة بوحدة R، 'be': انقل الوقف لنقطة الدخول بعد ربح بهذا المقدار من R}}"""
    CV = variants or globals()['CV']
    vopts = vopts or {}
    O, H, L, C = (df[k].values for k in ("open", "high", "low", "close"))
    idx = df.index
    fee = fee_bps / 1e4
    trades = {v: [] for v in CV}
    pos = {v: None for v in CV}
    pend = {v: None for v in CV}
    for i in range(len(df)):
        for v in CV:
            s = pend[v]
            if s and pos[v] is None:
                d = 1 if s["side"] == "long" else -1
                e = O[i]
                tgt = s["target"]
                if v.endswith("trunc") or v == "trunc":
                    opp = s["tags"]["opp"]
                    if opp is not None:
                        tgt = min(tgt, opp) if d == 1 else max(tgt, opp)
                ok = (s["stop"] < e < tgt) if d == 1 else (tgt < e < s["stop"])
                if ok:
                    risk = abs(e - s["stop"])
                    if v in ("trunc", "support_trunc") and abs(tgt - e) < MIN_RR_T * risk:
                        ok = False
                if ok:
                    risk = abs(e - s["stop"])
                    cmax = vopts.get(v, {}).get("cost")
                    if cmax is not None and 2 * fee * e / risk > cmax:
                        ok = False       # التكلفة تأكل جزءًا كبيرًا من المخاطرة: نتجاهل الصفقة
                if ok:
                    pos[v] = dict(d=d, e=e, stop=s["stop"], tgt=tgt, i=i, risk=abs(e - s["stop"]), be=False)
            pend[v] = None
            p = pos[v]
            if p:
                d = p["d"]
                px = None
                if (d == 1 and L[i] <= p["stop"]) or (d == -1 and H[i] >= p["stop"]):
                    px = min(p["stop"], O[i]) if d == 1 else max(p["stop"], O[i])
                elif (d == 1 and H[i] >= p["tgt"]) or (d == -1 and L[i] <= p["tgt"]):
                    px = max(p["tgt"], O[i]) if d == 1 else min(p["tgt"], O[i])
                elif i - p["i"] >= max_hold:
                    px = C[i]
                if px is None:
                    bo = vopts.get(v, {}).get("be")
                    if bo is not None and not p["be"]:
                        fav = (H[i] - p["e"]) if d == 1 else (p["e"] - L[i])
                        if fav >= bo * p["risk"]:
                            p["stop"] = p["e"]     # يسري من الشمعة التالية (تحفظًا)
                            p["be"] = True
                if px is not None:
                    risk = p["risk"]
                    g = d * (px - p["e"]) / risk
                    trades[v].append(dict(date=idx[p["i"]], side="long" if d == 1 else "short",
                                          gross_R=g, net_R=g - 2 * fee * p["e"] / risk))
                    pos[v] = None
        s = sigs.get(i)
        if s and "tags" in s and i + 1 < len(df):
            t = s["tags"]
            use = use_fn(s) if use_fn else {"base": True, "support": t["support"], "trunc": True,
                   "support_trunc": t["support"], "div": t["div"], "support_div": t["support"] and t["div"]}
            for v in CV:
                if use[v] and pos[v] is None:
                    pend[v] = s
    return trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yf-list")
    ap.add_argument("--period", default="15y")
    ap.add_argument("--interval", default="1d")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--fee-bps", type=float, default=10.0)
    d = fb.Config()
    ap.add_argument("--pivot-n", type=int, default=d.pivot_n)
    ap.add_argument("--flex", action="store_true")
    ap.add_argument("--max-hold", type=int, default=d.max_hold)
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    cfg = fb.Config(pivot_n=a.pivot_n, flex=a.flex, max_hold=a.max_hold, fee_bps=a.fee_bps)

    data = {}
    if a.demo:
        for i in range(12):
            data[f"DEMO{i}"] = zb.demo_asset("random", 700 + i)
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
        ap.error("حدد --demo أو --yf-list")
    if len(data) < 3:
        sys.exit("أحتاج 3 أصول على الأقل")

    tr, nsig = {}, 0
    for s, df in data.items():
        sigs = collect_signals(df, cfg)
        tag_signals(df, sigs, a.fee_bps)
        nsig += sum(1 for x in sigs.values() if "tags" in x)
        tr[s] = simulate(df, sigs, a.fee_bps, cfg.max_hold)
    lo = min(df.index[0] for df in data.values())
    hi = max(df.index[-1] for df in data.values())
    cut = lo + (hi - lo) * 0.7
    print(f"الأصول: {len(data)} | إشارات فيصل: {nsig} | من {lo.date()} إلى {hi.date()} | الفاصل 70/30 عند {cut.date()}")
    res = zb.summarize(tr, cut, alpha=0.01, variants=CV)
    base_pf = res["base"]["pf_te"] if res["base"] else float("nan")
    print(f"\n{'النسخة':<14}{'صفقات(قديم/أخير)':<19}{'PF قديم':<9}{'PF أخير':<9}{'ربح%':<7}{'R صافي':<8}{'R إجمالي':<9}{'p':<8}{'أصول+':<7}الحكم")
    for v in CV:
        r = res[v]
        if r is None:
            print(f"{v:<14}لا صفقات")
            continue
        verdict = r["verdict"]
        if v == "base":
            verdict = "(الأساس للمقارنة)"
        elif r["n_te"] < 30:
            verdict = "عينة صغيرة (<30) - لا دليل"
        elif verdict.startswith("ميزة") and not r["pf_te"] > base_pf:
            verdict = "لا ميزة مثبتة (لم يتفوق على الأساس)"
        fr = "-" if np.isnan(r["frac"]) else f"{r['frac']*100:.0f}%"
        print(f"{v:<14}{str(r['n_tr'])+'/'+str(r['n_te']):<19}{r['pf_tr']:<9.2f}{r['pf_te']:<9.2f}"
              f"{r['win_te']*100:<7.1f}{r['mean_net']:<8.3f}{r['mean_gross']:<9.3f}{r['p']:<8.3f}{fr:<7}{verdict}")
    if a.detail and res["base"]:
        te = res["base"]["df"]
        te = te[te.date >= cut].groupby("sym").net_R.agg(["count", "sum"])
        print("\nتفصيل base في الجزء الأخير: صفقات | مجموع R الصافي")
        for s, row in te.iterrows():
            print(f"  {s:<10}{int(row['count']):>4} | {row['sum']:+.1f}")
    print("\nتذكير: اختبار تاريخي وليس نصيحة استثمارية. أي 'ميزة محتملة' تحتاج إعادة تحقق على أصول وفترة مختلفة.")


if __name__ == "__main__":
    main()
