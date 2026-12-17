#!/usr/bin/env python3
"""
zones_bot.py - اختبار تاريخي لدرس "مناطق العرض والطلب" (النوخذة، الجزأين 1 و2) على عدة أصول معًا

قواعد ثابتة مترجمة من الدرس، ولا تُضبط على البيانات. كل الاختبارات تشترك في: دخول عند افتتاح الشمعة التالية،
الوقف خلف المنطقة، الهدف = أقرب منطقة معاكسة (وإلا 2R)، أقصى مدة 60 شمعة، عمولة تُخصم.

الجزء 1 (مناطق القمم والقيعان، 4 اختبارات):
  touch      : لمسة منطقة (قمة/قاع) ثم إغلاق يرفض كسرها
  candle     : + شمعة انعكاسية (مطرقة/شهاب، ابتلاعية، دوجي)
  divergence : + المنطقة تكوّنت مع دايفرجنس RSI
  both       : شمعة + دايفرجنس
الجزء 2 (6 اختبارات):
  role       : انقلاب الأدوار: كسر منطقة صحيح (إغلاقان أو 3%) ثم إعادة اختبارها من الجهة الأخرى
  falsebreak : كسر كاذب (أقل من إغلاقين وأقل من 3%) ثم عودة السعر: دخول مع العودة
  ma50       : ارتداد من المتوسط 50 في اتجاه صاعد/هابط (50 صاعد، 5 شموع فوقه، ثم لمسة وإغلاق فوقه)
  gap        : إعادة اختبار فجوة سعرية (>= 0.5 ATR) من اتجاهها
  fib        : تصحيح فيبوناتشي 50%-61.8% بعد موجة >= 3 ATR
  volume     : شمعة حجمها >= 3 أضعاف المتوسط عند قمة/قاع 20 شمعة = منطقة، والدخول عند أول إعادة اختبار
لم أختبر: الجزر السعرية، القنوات المتكررة، خطوط الاتجاه المائلة (تحتاج رسمًا يدويًا يصعب جعله قاعدة رقمية)،
ولا الأنماط/الأهداف (اختبرناها في faisal_bot).

معيار القبول (مثبّت قبل أي نتيجة)، على الجزء الأخير 30% من التواريخ، لكل اختبار:
  - >= 30 صفقة
  - PF صافٍ > 1.3
  - متوسط R الصافي > 0 وقيمة p (bootstrap) < 0.005   (= 0.05 / 10 اختبارات)
  - ربح موجب في 60% فأكثر من الأصول (التي فيها 3 صفقات فأكثر)

أمثلة:
  python zones_bot.py --demo random
  python zones_bot.py --yf-list "SPY,QQQ,GC=F,AAPL,1211.SR" --period 15y --detail
  python zones_bot.py --yf-list "BTC-USD,ETH-USD,SPY" --interval 1h --period 700d
المتطلبات: pip install pandas numpy yfinance
"""
import argparse
import sys

import numpy as np
import pandas as pd

PIVOT_N = 5          # عدد الشموع على كل جهة لتأكيد القمة/القاع
ZONE_MIN_ATR = 0.5   # أقل ارتفاع للمنطقة
ZONE_MAX_AGE = 250
MAX_HOLD = 60
BUFFER_ATR = 0.1
MIN_RISK_ATR = 0.3
MAX_RISK_ATR = 3.0
MIN_RR = 1.0
VARIANTS = ["touch", "candle", "divergence", "both", "role", "falsebreak", "ma50", "gap", "fib", "volume"]


# ----------------------------------------------------------------- البيانات
def load_yf(sym, period, interval):
    import yfinance as yf
    df = yf.download(sym, interval=interval, period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [x.lower() for x in df.columns]
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
    return df[["open", "high", "low", "close", "volume"]].dropna()


def demo_asset(kind, seed, n=3800):
    """random = مشي عشوائي (لا ميزة). meanrev = سعر يرتد حول مستوى (للتأكد أن الكود يلتقط الارتداد)."""
    rng = np.random.default_rng(seed)
    if kind == "meanrev":
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.93 * x[i - 1] + rng.normal(0, 0.011)
        c = 100 * np.exp(x)
    else:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.011, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    sp = np.abs(rng.normal(0, 0.004, n))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + sp), "low": np.minimum(o, c) * (1 - sp),
                         "close": c, "volume": rng.lognormal(10, 0.4, n) * (1 + 4 * (rng.random(n) < 0.02))},
                        index=pd.date_range("2011-01-03", periods=n, freq="B"))


# ----------------------------------------------------------------- المؤشرات (سببية)
def atr(df, n=14):
    pc = df["close"].shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def bull_candle(o, h, l, c, po, pc):
    rng = h - l
    if rng <= 0:
        return False
    body = abs(c - o)
    lw = min(o, c) - l
    hammer = lw >= 2 * body and (c - l) / rng >= 0.6 and body > 0
    engulf = c > o and pc < po and c >= po and o <= pc
    doji = body <= 0.1 * rng
    return hammer or engulf or doji


def bear_candle(o, h, l, c, po, pc):
    rng = h - l
    if rng <= 0:
        return False
    body = abs(c - o)
    uw = h - max(o, c)
    star = uw >= 2 * body and (h - c) / rng >= 0.6 and body > 0
    engulf = c < o and pc > po and c <= po and o >= pc
    doji = body <= 0.1 * rng
    return star or engulf or doji


# ----------------------------------------------------------------- المحرك
def backtest(df, fee_bps, on_bar=None):
    """يرجع قاموس: variant -> قائمة صفقات (إشارة واحدة قد تنطبق على أكثر من نسخة)."""
    n = len(df)
    O, H, L, C = (df[k].values for k in ("open", "high", "low", "close"))
    V = df["volume"].values if "volume" in df.columns else np.zeros(n)
    A = atr(df).values
    R = rsi(df["close"]).values
    SM = df["close"].rolling(50).mean().values
    idx = df.index
    zones, brks = [], []
    last_piv = {"H": None, "L": None}
    last_any = None
    last_ma = -99
    pos = {v: None for v in VARIANTS}
    trades = {v: [] for v in VARIANTS}
    fee = fee_bps / 1e4
    pending = []

    def close_trade(v, p, exit_px, t):
        risk = abs(p["entry"] - p["stop"])
        gross = p["dir"] * (exit_px - p["entry"]) / risk
        cost = 2 * fee * p["entry"] / risk
        trades[v].append(dict(date=idx[p["ei"]], side="long" if p["dir"] == 1 else "short",
                              gross_R=gross, net_R=gross - cost, bars=t - p["ei"]))

    def opp_target(d, c):
        if d == 1:
            o = [q["lo"] for q in zones if q["kind"] == "S" and q["lo"] > c]
            return min(o) if o else None
        o = [q["hi"] for q in zones if q["kind"] == "D" and q["hi"] < c]
        return max(o) if o else None

    for t in range(n):
        # 1) تنفيذ الإشارات المعلقة عند افتتاح هذه الشمعة
        for variants, sig in pending:
            d = sig["dir"]
            entry = O[t]
            stop = sig["stop"]
            risk = (entry - stop) * d
            if risk <= 0:
                continue
            tgt = sig["target"] if sig["target"] is not None else entry + d * 2 * risk
            if (tgt - entry) * d < MIN_RR * risk:
                continue
            for v in variants:
                if pos[v] is None:
                    pos[v] = dict(dir=d, entry=entry, stop=stop, target=tgt, ei=t)
        pending = []
        # 2) إدارة المراكز المفتوحة (الوقف له الأولوية داخل الشمعة)
        for v in VARIANTS:
            p = pos[v]
            if p is None:
                continue
            d = p["dir"]
            hit_stop = (L[t] <= p["stop"]) if d == 1 else (H[t] >= p["stop"])
            hit_tgt = (H[t] >= p["target"]) if d == 1 else (L[t] <= p["target"])
            if hit_stop:
                px = min(p["stop"], O[t]) if d == 1 else max(p["stop"], O[t])
                close_trade(v, p, px, t)
                pos[v] = None
            elif hit_tgt:
                px = max(p["target"], O[t]) if d == 1 else min(p["target"], O[t])
                close_trade(v, p, px, t)
                pos[v] = None
            elif t - p["ei"] >= MAX_HOLD:
                close_trade(v, p, C[t], t)
                pos[v] = None
        if t < 60 or np.isnan(A[t]) or np.isnan(SM[t]):
            continue
        a = A[t]
        # 3) متابعة الكسور: كسر صحيح (إغلاقان أو 3%) => انقلاب أدوار، وإلا كسر كاذب
        nb = []
        for b in brks:
            z = b["z"]
            below = z["kind"] == "D"
            still = (C[t] < z["lo"]) if below else (C[t] > z["hi"])
            if still:
                b["n"] += 1
                b["ext"] = min(b["ext"], L[t]) if below else max(b["ext"], H[t])
                if b["n"] >= 2 and not b["valid"]:
                    b["valid"] = True
                    zones.append(_flip(z, t))
                if t - b["tb"] < 3:
                    nb.append(b)
            else:
                if not b["valid"]:     # كسر كاذب: دخول مع عودة السعر
                    if below:
                        stop = b["ext"] - BUFFER_ATR * a
                        _queue(pending, ["falsebreak"], 1, stop, opp_target(1, C[t]), C[t], a)
                    else:
                        stop = b["ext"] + BUFFER_ATR * a
                        _queue(pending, ["falsebreak"], -1, stop, opp_target(-1, C[t]), C[t], a)
        brks = nb
        # 4) إلغاء المناطق المكسورة/القديمة
        keep = []
        for z in zones:
            if t - z["born"] > ZONE_MAX_AGE:
                continue
            broke = (z["kind"] == "D" and C[t] < z["lo"]) or (z["kind"] == "S" and C[t] > z["hi"])
            if broke:
                if z["src"] == "pivot":
                    deep = abs(C[t] - (z["lo"] if z["kind"] == "D" else z["hi"])) / C[t] >= 0.03
                    b = dict(z=z, tb=t, n=1, valid=False,
                             ext=L[t] if z["kind"] == "D" else H[t])
                    if deep:
                        b["valid"] = True
                        zones_new = _flip(z, t)
                        keep.append(zones_new)
                    brks.append(b)
                continue
            keep.append(z)
        zones = keep
        # 5) إشارات لمس المناطق (قبل إضافة مناطق جديدة في هذه الشمعة)
        for z in zones:
            if z["used"] or z["born"] >= t:
                continue
            if z["kind"] == "D" and L[t] <= z["hi"]:
                z["used"] = True
                if C[t] > z["hi"]:
                    stop = min(z["lo"], L[t]) - BUFFER_ATR * a
                    vs = _variants(z, bull_candle(O[t], H[t], L[t], C[t], O[t - 1], C[t - 1]))
                    _queue(pending, vs, 1, stop, opp_target(1, C[t]), C[t], a)
            elif z["kind"] == "S" and H[t] >= z["lo"]:
                z["used"] = True
                if C[t] < z["lo"]:
                    stop = max(z["hi"], H[t]) + BUFFER_ATR * a
                    vs = _variants(z, bear_candle(O[t], H[t], L[t], C[t], O[t - 1], C[t - 1]))
                    _queue(pending, vs, -1, stop, opp_target(-1, C[t]), C[t], a)
        # 6) ارتداد من المتوسط 50
        if t - last_ma >= 10 and SM[t] > SM[t - 10] and (C[t - 5:t] > SM[t - 5:t]).all() \
                and L[t] <= SM[t] < C[t]:
            last_ma = t
            _queue(pending, ["ma50"], 1, L[t] - BUFFER_ATR * a, opp_target(1, C[t]), C[t], a)
        elif t - last_ma >= 10 and SM[t] < SM[t - 10] and (C[t - 5:t] < SM[t - 5:t]).all() \
                and H[t] >= SM[t] > C[t]:
            last_ma = t
            _queue(pending, ["ma50"], -1, H[t] + BUFFER_ATR * a, opp_target(-1, C[t]), C[t], a)
        # 7) مناطق جديدة: فجوات
        if L[t] > H[t - 1] + 0.5 * a:
            zones.append(dict(kind="D", lo=H[t - 1], hi=L[t], born=t, src="gap", div=False, used=False))
        elif H[t] < L[t - 1] - 0.5 * a:
            zones.append(dict(kind="S", lo=H[t], hi=L[t - 1], born=t, src="gap", div=False, used=False))
        # 8) مناطق جديدة: شمعة حجم مرتفع عند قمة/قاع
        if V[t] > 0:
            av = V[t - 20:t].mean()
            if av > 0 and V[t] >= 3 * av and H[t] - L[t] >= 1.5 * a:
                mid = (H[t] + L[t]) / 2
                if C[t] < O[t] and H[t] >= H[t - 20:t].max():
                    zones.append(dict(kind="S", lo=mid, hi=H[t], born=t, src="volume", div=False, used=False))
                elif C[t] > O[t] and L[t] <= L[t - 20:t].min():
                    zones.append(dict(kind="D", lo=L[t], hi=mid, born=t, src="volume", div=False, used=False))
        # 9) تأكيد قمة/قاع عند الشمعة p = t - PIVOT_N: منطقة + فيبوناتشي
        p = t - PIVOT_N
        if p >= PIVOT_N:
            win_h = H[p - PIVOT_N:t + 1]
            win_l = L[p - PIVOT_N:t + 1]
            if H[p] >= win_h.max() and (win_h == H[p]).sum() == 1:
                hi = H[p]
                lo = max(O[p], C[p])
                if hi - lo < ZONE_MIN_ATR * a:
                    lo = hi - ZONE_MIN_ATR * a
                lp = last_piv["H"]
                div = bool(lp and p - lp[0] <= 80 and H[p] > lp[1] and R[p] < lp[2])
                last_piv["H"] = (p, H[p], R[p])
                zones.append(dict(kind="S", lo=lo, hi=hi, born=t, src="pivot", div=div, used=False))
                _fib(zones, last_any, ("H", p, H[p]), a, C[t], t)
                last_any = ("H", p, H[p])
            if L[p] <= win_l.min() and (win_l == L[p]).sum() == 1:
                lo = L[p]
                hi = min(O[p], C[p])
                if hi - lo < ZONE_MIN_ATR * a:
                    hi = lo + ZONE_MIN_ATR * a
                lp = last_piv["L"]
                div = bool(lp and p - lp[0] <= 80 and L[p] < lp[1] and R[p] > lp[2])
                last_piv["L"] = (p, L[p], R[p])
                zones.append(dict(kind="D", lo=lo, hi=hi, born=t, src="pivot", div=div, used=False))
                _fib(zones, last_any, ("L", p, L[p]), a, C[t], t)
                last_any = ("L", p, L[p])
        if on_bar is not None:
            on_bar(t, zones, a)
    return trades


def _flip(z, t):
    """انقلاب أدوار: الدعم المكسور يصبح مقاومة (عرض) والعكس."""
    return dict(kind="S" if z["kind"] == "D" else "D", lo=z["lo"], hi=z["hi"], born=t,
                src="role", div=False, used=False)


def _fib(zones, prev, new, a, close, t):
    if not prev or prev[0] == new[0] or new[1] - prev[1] > 120:
        return
    leg = abs(new[2] - prev[2])
    if leg < 3 * a:
        return
    if new[0] == "H":      # موجة صاعدة => منطقة طلب عند تصحيح 50%-61.8%
        hi, lo = new[2] - 0.5 * leg, new[2] - 0.618 * leg
        if close > hi:
            zones.append(dict(kind="D", lo=lo, hi=hi, born=t, src="fib", div=False, used=False))
    else:
        lo, hi = new[2] + 0.5 * leg, new[2] + 0.618 * leg
        if close < lo:
            zones.append(dict(kind="S", lo=lo, hi=hi, born=t, src="fib", div=False, used=False))


def _variants(z, candle):
    s = z["src"]
    if s == "pivot":
        vs = ["touch"]
        if candle:
            vs.append("candle")
        if z["div"]:
            vs.append("divergence")
        if candle and z["div"]:
            vs.append("both")
        return vs
    return [{"role": "role", "gap": "gap", "fib": "fib", "volume": "volume"}[s]]


def _queue(pending, vs, d, stop, target, close, a):
    risk = abs(close - stop)
    if risk < MIN_RISK_ATR * a or risk > MAX_RISK_ATR * a:
        return
    pending.append((vs, dict(dir=d, stop=stop, target=target)))


# ----------------------------------------------------------------- الإحصاء
def pf(x):
    x = np.asarray(x, float)
    w, l = x[x > 0].sum(), -x[x < 0].sum()
    return np.inf if l == 0 and w > 0 else (w / l if l > 0 else 0.0)


def boot_p(x, n=4000, seed=0):
    """p لأن متوسط R > 0: نُعيد سحب الصفقات بعد طرح المتوسط (فرضية صفرية)."""
    x = np.asarray(x, float)
    if len(x) < 5:
        return 1.0
    rng = np.random.default_rng(seed)
    obs = x.mean()
    c = x - obs
    m = rng.choice(c, size=(n, len(c)), replace=True).mean(axis=1)
    return float((m >= obs).mean())


def summarize(tr, cut, alpha=0.005, variants=None):
    out = {}
    for v in (variants or VARIANTS):
        rows = []
        for sym, t in tr.items():
            for x in t[v]:
                rows.append(dict(sym=sym, **x))
        d = pd.DataFrame(rows)
        if d.empty:
            out[v] = None
            continue
        te = d[d.date >= cut]
        tn = d[d.date < cut]
        per = te.groupby("sym").net_R.agg(["count", "sum"])
        per = per[per["count"] >= 3]
        frac = float((per["sum"] > 0).mean()) if len(per) else float("nan")
        res = dict(n_tr=len(tn), n_te=len(te), pf_tr=pf(tn.net_R) if len(tn) else float("nan"),
                   pf_te=pf(te.net_R) if len(te) else float("nan"),
                   win_te=float((te.net_R > 0).mean()) if len(te) else float("nan"),
                   mean_net=float(te.net_R.mean()) if len(te) else float("nan"),
                   mean_gross=float(te.gross_R.mean()) if len(te) else float("nan"),
                   p=boot_p(te.net_R.values) if len(te) else 1.0, frac=frac, nassets=len(per), df=d)
        ok = (res["n_te"] >= 30 and res["pf_te"] > 1.3 and res["mean_net"] > 0 and res["p"] < alpha
              and (frac >= 0.6 if len(per) else False))
        res["verdict"] = "ميزة محتملة (أعد التحقق)" if ok else "لا ميزة مثبتة"
        out[v] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yf-list")
    ap.add_argument("--period", default="15y")
    ap.add_argument("--interval", default="1d")
    ap.add_argument("--demo", choices=["random", "meanrev"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fee-bps", type=float, default=10.0)
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()

    data = {}
    if a.demo:
        for i in range(12):
            data[f"DEMO{i}"] = demo_asset(a.demo, a.seed * 100 + i)
    elif a.yf_list:
        for s in [x.strip() for x in a.yf_list.split(",") if x.strip()]:
            try:
                df = load_yf(s, a.period, a.interval)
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

    tr = {s: backtest(df, a.fee_bps) for s, df in data.items()}
    lo = min(df.index[0] for df in data.values())
    hi = max(df.index[-1] for df in data.values())
    cut = lo + (hi - lo) * 0.7
    print(f"الأصول: {len(data)} | من {lo.date()} إلى {hi.date()} | الفاصل 70/30 عند {cut.date()} | عمولة {a.fee_bps}bp/جهة")
    res = summarize(tr, cut)
    print(f"\n{'النسخة':<11}{'صفقات(قديم/أخير)':<19}{'PF قديم':<9}{'PF أخير':<9}{'ربح%':<7}{'R صافي':<8}{'R إجمالي':<9}{'p':<8}{'أصول+':<7}الحكم")
    for v in VARIANTS:
        r = res[v]
        if r is None:
            print(f"{v:<11}لا صفقات")
            continue
        fr = "-" if np.isnan(r["frac"]) else f"{r['frac']*100:.0f}%"
        print(f"{v:<11}{str(r['n_tr'])+'/'+str(r['n_te']):<19}{r['pf_tr']:<9.2f}{r['pf_te']:<9.2f}"
              f"{r['win_te']*100:<7.1f}{r['mean_net']:<8.3f}{r['mean_gross']:<9.3f}{r['p']:<8.3f}{fr:<7}{r['verdict']}")
    if a.detail:
        print("\nتفصيل كل أصل (النسخة touch، الجزء الأخير): صفقات | مجموع R الصافي")
        d = res["touch"]["df"] if res["touch"] else None
        if d is not None:
            te = d[d.date >= cut].groupby("sym").net_R.agg(["count", "sum"])
            for s, row in te.iterrows():
                print(f"  {s:<10}{int(row['count']):>4} | {row['sum']:+.1f}")
    print("\nتذكير: اختبار تاريخي وليس نصيحة استثمارية. أي 'ميزة محتملة' تحتاج إعادة تحقق على أصول وفترة مختلفة.")


if __name__ == "__main__":
    main()
