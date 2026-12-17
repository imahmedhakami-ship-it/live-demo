#!/usr/bin/env python3
"""
بوت نمط الفيصل (Faisal Pattern) - كاشف + اختبار تاريخي + مراقب إشارات

الفكرة:
  الإيجابي (شراء): قاع L1 -> قمة H (خط العنق) -> قاع L2، مع وجود قمة أعلى من H على اليسار.
      الدخول: إغلاق شمعة فوق H.   الهدف: H + (H - أدنى قاع)
  العكسي (بيع): قمة H1 -> قاع L (خط العنق) -> قمة H2، مع وجود قاع أدنى من L على اليسار.
      الدخول: إغلاق شمعة تحت L.   الهدف: L - (أعلى قمة - L)

هذا البوت لا ينفذ أي أوامر حقيقية: اختبار تاريخي + تنبيهات فقط.
المتطلبات: pip install pandas numpy   (اختياري: ccxt للعملات الرقمية، yfinance للأسهم)

أمثلة:
  python faisal_bot.py backtest --demo
  python faisal_bot.py backtest --csv data.csv
  python faisal_bot.py backtest --ccxt binance BTC/USDT --tf 1h --bars 5000
  python faisal_bot.py backtest --yf AAPL --tf 1h --period 2y
  python faisal_bot.py scan --ccxt binance BTC/USDT --tf 1h --loop 300
"""
import argparse
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- الإعدادات
@dataclass
class Config:
    pivot_n: int = 5            # عدد الشموع على كل جانب لتحديد القمة/القاع
    left_lookback: int = 120    # أقصى مسافة للبحث عن القمة/القاع الأعلى/الأدنى على اليسار
    max_wait: int = 30          # أقصى عدد شموع بين القاع الثاني والاختراق
    stop_mode: str = "base"     # base: وقف خلف القاع (أو القمة) | mid: عند خط الوسط السفلي
    min_rr: float = 0.8         # أدنى نسبة عائد/مخاطرة مقبولة عند الدخول
    min_height_pct: float = 0.5  # أدنى ارتفاع للنمط كنسبة % من السعر (تصفية الضوضاء)
    max_hold: int = 100         # أقصى مدة للصفقة بالشموع
    risk_pct: float = 1.0       # % من الرصيد المخاطر بها في كل صفقة
    fee_bps: float = 5.0        # عمولة لكل جهة (نقطة أساس)
    allow_short: bool = True
    equity: float = 10_000.0
    trend_ema: int = 0          # 0 = معطّل. شراء فقط إذا كان ميل EMA صاعدًا، وبيع فقط إذا كان هابطًا
    trend_slope_bars: int = 20  # المدة التي يُقاس بها ميل EMA
    min_atr: float = 0.0        # 0 = معطّل. أدنى ارتفاع للنمط كمضاعف لـ ATR (14)
    flex: bool = False          # طريقة المحاضر: أدنى قاع في النافذة + أعلى قمة بينهما (القمة الرئيسية)
    max_width: int = 250        # أقصى عرض للنمط بالشموع في وضع flex


@dataclass
class Pivot:
    idx: int
    kind: str   # "H" أو "L"
    price: float


# ----------------------------------------------------------------- كاشف النمط
class Engine:
    """يعالج الشموع واحدة واحدة (بدون استشراف المستقبل) ويُرجع إشارة عند الاختراق."""

    def __init__(self, df: pd.DataFrame, cfg: Config):
        self.h = df["high"].values
        self.l = df["low"].values
        self.c = df["close"].values
        self.cfg = cfg
        self.piv: list[Pivot] = []
        self.ema = df["close"].ewm(span=cfg.trend_ema, adjust=False).mean().values if cfg.trend_ema else None
        pc = df["close"].shift()
        tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
        self.atr = tr.rolling(14).mean().values
        self.vol = df["volume"].values if "volume" in df.columns else None
        self.ema_f = df["close"].ewm(span=100, adjust=False).mean().values   # لقياس المسافة عن الاتجاه فقط

    def _add(self, p: Pivot):
        if self.piv and self.piv[-1].kind == p.kind:
            last = self.piv[-1]
            if (p.kind == "H" and p.price >= last.price) or (p.kind == "L" and p.price <= last.price):
                self.piv[-1] = p      # نبقي الأكثر تطرفًا من نفس النوع
        else:
            self.piv.append(p)

    def _check_pivot(self, i: int):
        n = self.cfg.pivot_n
        k = i - n                      # القمة/القاع يتأكد بعد n شموع
        if k < n:
            return
        if self.h[k] == self.h[k - n:i + 1].max():
            self._add(Pivot(k, "H", self.h[k]))
        if self.l[k] == self.l[k - n:i + 1].min():
            self._add(Pivot(k, "L", self.l[k]))

    def process_bar(self, i: int):
        self._check_pivot(i)
        if len(self.piv) < 3:
            return None
        if self.cfg.flex:
            return self._flex_long(i) or (self._flex_short(i) if self.cfg.allow_short else None)
        return self._long_signal(i) or (self._short_signal(i) if self.cfg.allow_short else None)

    # --- شراء
    def _long_signal(self, i):
        cfg, p = self.cfg, self.piv
        l2, hh, l1 = p[-1], p[-2], p[-3]
        if (l1.kind, hh.kind, l2.kind) != ("L", "H", "L") or i - l2.idx > cfg.max_wait:
            return None
        neck, base = hh.price, min(l1.price, l2.price)
        height = neck - base
        if height / neck * 100 < cfg.min_height_pct:
            return None
        # شرط اليسار: قمة أعلى من خط العنق قبل القاع الأول
        left = next((q for q in reversed(p[:-3]) if q.kind == "H" and q.price > neck and 0 < l1.idx - q.idx <= cfg.left_lookback), None)
        if left is None:
            return None
        # اختراق أول مرة فقط، وبدون كسر القاع الثاني
        prev = self.c[l2.idx + 1:i]
        if self.c[i] <= neck or (len(prev) and prev.max() > neck):
            return None
        if self.l[l2.idx + 1:i + 1].min() < l2.price:
            return None
        target = neck + height
        stop = base if cfg.stop_mode == "base" else base + height * 0.5
        return self._pack("long", i, neck, target, stop, (l1, hh, l2), height, left)

    # --- بيع (العكسي)
    def _short_signal(self, i):
        cfg, p = self.cfg, self.piv
        h2, ll, h1 = p[-1], p[-2], p[-3]
        if (h1.kind, ll.kind, h2.kind) != ("H", "L", "H") or i - h2.idx > cfg.max_wait:
            return None
        neck, top = ll.price, max(h1.price, h2.price)
        height = top - neck
        if height / neck * 100 < cfg.min_height_pct:
            return None
        left = next((q for q in reversed(p[:-3]) if q.kind == "L" and q.price < neck and 0 < h1.idx - q.idx <= cfg.left_lookback), None)
        if left is None:
            return None
        prev = self.c[h2.idx + 1:i]
        if self.c[i] >= neck or (len(prev) and prev.min() < neck):
            return None
        if self.h[h2.idx + 1:i + 1].max() > h2.price:
            return None
        target = neck - height
        stop = top if cfg.stop_mode == "base" else top - height * 0.5
        return self._pack("short", i, neck, target, stop, (h1, ll, h2), height, left)

    # --- طريقة "القمة الرئيسية" (كما في شرح المحاضر): القاع الأدنى في النافذة + أعلى قمة بين القاعين
    def _flex_long(self, i):
        cfg, p = self.cfg, self.piv
        l2 = p[-1]
        if l2.kind != "L" or i - l2.idx > cfg.max_wait:
            return None
        cands = [q for q in p[:-1] if q.kind == "L" and 0 < l2.idx - q.idx <= cfg.max_width]
        if not cands:
            return None
        l1 = min(cands, key=lambda q: q.price)
        a, b = l1.idx, l2.idx
        seg = self.h[a:b + 1]
        neck = float(seg.max())
        mid = Pivot(a + int(seg.argmax()), "H", neck)
        base = min(l1.price, l2.price)
        height = neck - base
        if height <= 0 or height / neck * 100 < cfg.min_height_pct:
            return None
        left = next((q for q in reversed(p) if q.kind == "H" and q.idx < a and q.price > neck
                     and a - q.idx <= cfg.left_lookback), None)
        if left is None:
            return None
        prev = self.c[b + 1:i]
        if self.c[i] <= neck or (len(prev) and prev.max() > neck):
            return None
        if self.l[b + 1:i + 1].min() < l2.price:
            return None
        target = neck + height
        stop = base if cfg.stop_mode == "base" else base + height * 0.5
        return self._pack("long", i, neck, target, stop, (l1, mid, l2), height, left)

    def _flex_short(self, i):
        cfg, p = self.cfg, self.piv
        h2 = p[-1]
        if h2.kind != "H" or i - h2.idx > cfg.max_wait:
            return None
        cands = [q for q in p[:-1] if q.kind == "H" and 0 < h2.idx - q.idx <= cfg.max_width]
        if not cands:
            return None
        h1 = max(cands, key=lambda q: q.price)
        a, b = h1.idx, h2.idx
        seg = self.l[a:b + 1]
        neck = float(seg.min())
        mid = Pivot(a + int(seg.argmin()), "L", neck)
        top = max(h1.price, h2.price)
        height = top - neck
        if height <= 0 or height / neck * 100 < cfg.min_height_pct:
            return None
        left = next((q for q in reversed(p) if q.kind == "L" and q.idx < a and q.price < neck
                     and a - q.idx <= cfg.left_lookback), None)
        if left is None:
            return None
        prev = self.c[b + 1:i]
        if self.c[i] >= neck or (len(prev) and prev.min() < neck):
            return None
        if self.h[b + 1:i + 1].max() > h2.price:
            return None
        target = neck - height
        stop = top if cfg.stop_mode == "base" else top - height * 0.5
        return self._pack("short", i, neck, target, stop, (h1, mid, h2), height, left)

    def _filters_ok(self, side, i, height):
        cfg = self.cfg
        if cfg.min_atr and not (height >= cfg.min_atr * self.atr[i]):
            return False
        if cfg.trend_ema:
            k = cfg.trend_slope_bars
            if i < cfg.trend_ema + k:
                return False
            slope = self.ema[i] - self.ema[i - k]
            if (side == "long" and slope <= 0) or (side == "short" and slope >= 0):
                return False
        return True

    def _pack(self, side, i, neck, target, stop, pts, height, left):
        if not self._filters_ok(side, i, height):
            return None
        entry = self.c[i]
        risk = abs(entry - stop)
        reward = abs(target - entry)
        valid_side = (stop < entry < target) if side == "long" else (target < entry < stop)
        if not valid_side or risk == 0 or reward / risk < self.cfg.min_rr:
            return None
        first, second = pts[0], pts[2]
        atr = self.atr[i] if self.atr[i] > 0 else np.nan
        vr = np.nan
        if self.vol is not None and i >= 20:
            m = self.vol[i - 20:i].mean()
            vr = self.vol[i] / m if m > 0 else np.nan
        sign = 1 if side == "long" else -1
        feat = dict(
            depth_ratio=abs(second.price - neck) / height,   # عمق القاع/القمة الثانية (1 = الأعمق)
            asym=abs(first.price - second.price) / height,   # عدم التماثل بين القاعين
            width=second.idx - first.idx,                    # عرض النمط بالشموع
            wait_bars=i - second.idx,                        # شموع بين النقطة الثانية والاختراق
            vol_ratio=vr,                                    # حجم التداول عند الاختراق
            left_prom=abs(left.price - neck) / height,       # بروز القمة/القاع الأيسر
            trend_dist=sign * (self.c[i] - self.ema_f[i]) / atr,  # المسافة عن EMA100 بموازاة الصفقة
        )
        return dict(side=side, bar=i, neck=neck, target=target, stop=stop, ref_price=entry,
                    rr=round(reward / risk, 2), points=[(q.idx, q.kind, q.price) for q in pts], feat=feat)


# ----------------------------------------------------------------- الاختبار التاريخي
def backtest(df: pd.DataFrame, cfg: Config):
    eng = Engine(df, cfg)
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    idx = df.index
    equity, trades, pos, pending = cfg.equity, [], None, None

    for i in range(len(df)):
        # 1) تنفيذ إشارة الشمعة السابقة عند افتتاح هذه الشمعة
        if pending and pos is None:
            s, entry = pending, o[i]
            ok = (s["stop"] < entry < s["target"]) if s["side"] == "long" else (s["target"] < entry < s["stop"])
            if ok:
                risk_amt = equity * cfg.risk_pct / 100
                qty = min(risk_amt / abs(entry - s["stop"]), equity / entry)   # بدون رافعة
                pos = dict(s, entry=entry, qty=qty, risk_amt=risk_amt, open_i=i)
        pending = None

        # 2) إدارة الصفقة المفتوحة
        if pos:
            long = pos["side"] == "long"
            exit_p, reason = None, None
            if (long and l[i] <= pos["stop"]) or (not long and h[i] >= pos["stop"]):
                exit_p = min(pos["stop"], o[i]) if long else max(pos["stop"], o[i])
                reason = "stop"                       # الأولوية للوقف عند التعارض (تحفظًا)
            elif (long and h[i] >= pos["target"]) or (not long and l[i] <= pos["target"]):
                exit_p = max(pos["target"], o[i]) if long else min(pos["target"], o[i])
                reason = "target"
            elif i - pos["open_i"] >= cfg.max_hold:
                exit_p, reason = c[i], "timeout"
            if exit_p is not None:
                d = 1 if long else -1
                fees = (pos["entry"] + exit_p) * pos["qty"] * cfg.fee_bps / 1e4
                gross = d * (exit_p - pos["entry"]) * pos["qty"]
                pnl = gross - fees
                equity += pnl
                trades.append(dict(side=pos["side"], open_time=idx[pos["open_i"]], close_time=idx[i],
                                   entry=pos["entry"], exit=exit_p, neck=pos["neck"], stop=pos["stop"], target=pos["target"],
                                   reason=reason, pnl=pnl, R=pnl / pos["risk_amt"], gross_R=gross / pos["risk_amt"], equity=equity, **pos["feat"]))
                pos = None

        # 3) تحديث الكاشف وتسجيل إشارة جديدة
        sig = eng.process_bar(i)
        if sig and pos is None and i + 1 < len(df):
            pending = sig
    return trades


def report(trades, cfg: Config, df: pd.DataFrame, title=""):
    if title:
        print(f"\n##### {title} #####")
    if not trades:
        print("No trades found. Try a different timeframe/pivot_n or more data.")
        return
    t = pd.DataFrame(trades)
    wins, losses = t[t.pnl > 0], t[t.pnl <= 0]
    gross_loss = abs(losses.pnl.sum())
    pf = wins.pnl.sum() / gross_loss if gross_loss else float("inf")
    eq = pd.concat([pd.Series([cfg.equity]), t.equity.reset_index(drop=True)])
    mdd = ((eq - eq.cummax()) / eq.cummax()).min() * 100
    bh = (df.close.iloc[-1] / df.close.iloc[0] - 1) * 100
    print("=" * 46)
    print(f"Period        : {df.index[0]} -> {df.index[-1]}")
    print(f"Trades        : {len(t)}  (long {int((t.side=='long').sum())} / short {int((t.side=='short').sum())})")
    print(f"Win rate      : {len(wins)/len(t)*100:.1f}%")
    print(f"Avg R         : {t.R.mean():.2f}")
    print(f"Profit factor : {pf:.2f}")
    print(f"Net return    : {(t.equity.iloc[-1]/cfg.equity-1)*100:.1f}%   (buy&hold {bh:.1f}%)")
    print(f"Max drawdown  : {mdd:.1f}%")
    print(f"Exits         : {t.reason.value_counts().to_dict()}")
    print("=" * 46)
    t.to_csv("faisal_trades.csv", index=False)
    print("Saved: faisal_trades.csv")


# ----------------------------------------------------------------- مصادر البيانات
def demo_data(n=6000, seed=7):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.004, n) + np.sin(np.linspace(0, 24, n)) * 0.0006
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    spr = np.abs(rng.normal(0, 0.003, n))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * (1 + spr),
                         "low": np.minimum(open_, close) * (1 - spr), "close": close, "volume": rng.lognormal(0, 0.5, n)},
                        index=pd.date_range("2024-01-01", periods=n, freq="h"))


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [x.strip().lower() for x in df.columns]
    tcol = next((x for x in ("timestamp", "time", "date", "datetime") if x in df.columns), None)
    if tcol:
        t = df[tcol]
        if pd.api.types.is_numeric_dtype(t):
            df.index = pd.to_datetime(t, unit="ms" if t.iloc[0] > 1e11 else "s")
        else:
            df.index = pd.to_datetime(t)
    cols = ["open", "high", "low", "close"] + (["volume"] if "volume" in df.columns else [])
    return df[cols].astype(float).sort_index()


def load_ccxt(exchange, symbol, tf, bars):
    import ccxt
    ex = getattr(ccxt, exchange)()
    tf_ms = ex.parse_timeframe(tf) * 1000
    since, rows = ex.milliseconds() - bars * tf_ms, []
    while len(rows) < bars:
        batch = ex.fetch_ohlcv(symbol, tf, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + tf_ms
        if len(batch) < 2:
            break
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).drop_duplicates("ts")
    df.index = pd.to_datetime(df.ts, unit="ms")
    return df[["open", "high", "low", "close", "volume"]].iloc[:-1]      # نحذف الشمعة غير المكتملة


def load_yf(symbol, tf, period):
    import yfinance as yf
    df = yf.download(symbol, interval=tf, period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [x.lower() for x in df.columns]
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
    cols = ["open", "high", "low", "close"] + (["volume"] if "volume" in df.columns else [])
    return df[cols].dropna().iloc[:-1]


def load_data(a):
    if a.demo:
        return demo_data()
    if a.csv:
        return load_csv(a.csv)
    if a.ccxt:
        return load_ccxt(a.ccxt[0], a.ccxt[1], a.tf, a.bars)
    if a.yf:
        return load_yf(a.yf, a.tf, a.period)
    sys.exit("Choose a data source: --demo | --csv | --ccxt | --yf")


# ----------------------------------------------------------------- البحث: ما الذي يفصل الرابحة عن الخاسرة؟
FEATS = ["depth_ratio", "asym", "width", "wait_bars", "vol_ratio", "left_prom", "trend_dist"]


def _stats(t):
    if len(t) == 0:
        return "n=0"
    g, l = t.R[t.R > 0].sum(), abs(t.R[t.R <= 0].sum())
    pf = g / l if l else float("inf")
    return f"n={len(t):3d} win={(t.R > 0).mean() * 100:4.1f}% avgR={t.R.mean():+.2f} PF={pf:.2f}"


def _corrs(Rk, y):
    Xz = Rk - Rk.mean(0)
    s = Xz.std(0)
    s[s == 0] = np.nan
    yz = y - y.mean()
    return np.nan_to_num((Xz * yz[:, None]).mean(0) / (s * yz.std()))


def research(a, cfg):
    from dataclasses import replace
    cfg = replace(cfg, min_rr=0.0)          # بدون تصفية حتى لا نحجب معلومة
    if a.demo:
        sources = [(f"demo{k}", demo_data(seed=k)) for k in range(1, 9)]
    else:
        if not a.yf_list:
            sys.exit("Use --yf-list \"BTC-USD,ETH-USD,...\" (or --demo)")
        sources = []
        for sym in [x.strip() for x in a.yf_list.split(",") if x.strip()]:
            try:
                d = load_yf(sym, a.tf, a.period)
            except Exception as e:
                print(f"skip {sym}: {e}")
                continue
            if len(d) >= 300:
                sources.append((sym, d))
            else:
                print(f"skip {sym}: not enough data")
    if not sources:
        sys.exit("No data loaded.")
    rows = []
    for name, d in sources:
        tr = backtest(d, cfg)
        for t in tr:
            t["symbol"] = name
        rows += tr
        print(f"{name:10s} bars={len(d):6d} trades={len(tr)}")
    if len(rows) < 80:
        sys.exit(f"Only {len(rows)} trades: too few for a reliable analysis. Add more symbols.")
    T = pd.DataFrame(rows).sort_values("open_time").reset_index(drop=True)
    T.to_csv("research_trades.csv", index=False)
    t0, t1 = min(d.index[0] for _, d in sources), max(d.index[-1] for _, d in sources)
    cut = t0 + (t1 - t0) * 0.7
    train, test = T[T.close_time < cut], T[T.open_time >= cut]
    print(f"\nSplit date: {cut}  | train {len(train)} trades, test {len(test)} trades")
    if len(train) < 50 or len(test) < 30:
        sys.exit("Too few trades in train/test. Add more symbols or a longer period.")
    print("\nBASELINE (no filter)")
    print("  train:", _stats(train))
    print("  test :", _stats(test))

    X = train[FEATS].astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0)
    Rk, y = X.rank().values, train.gross_R.rank().values
    obs = _corrs(Rk, y)
    best = np.abs(obs).max()
    rng = np.random.default_rng(0)
    perm = np.array([np.abs(_corrs(Rk, rng.permutation(y))).max() for _ in range(1000)])
    p = float((perm >= best).mean())

    print("\nTRAIN ONLY: feature vs result (avg gross R by lowest/middle/highest third)")
    print(f"{'feature':12s} corr    low    mid   high")
    for k, f in enumerate(FEATS):
        try:
            bins = pd.qcut(X[f].rank(method="first"), 3, labels=False)
            m = train.gross_R.groupby(bins).mean().reindex([0, 1, 2]).values
        except ValueError:
            m = [np.nan] * 3
        print(f"{f:12s}{obs[k]:+.2f}  {m[0]:+.2f}  {m[1]:+.2f}  {m[2]:+.2f}")

    k = int(np.abs(obs).argmax())
    f, med, hi = FEATS[k], float(X[FEATS[k]].median()), obs[k] > 0

    def keep(df):
        v = df[f].astype(float).replace([np.inf, -np.inf], np.nan).fillna(med)
        return df[v >= med] if hi else df[v <= med]

    tk, sk = keep(train), keep(test)
    print(f"\nBest feature on train: {f} (keep trades with {f} {'>=' if hi else '<='} {med:.3f})")
    print(f"Permutation p-value (accounts for testing {len(FEATS)} features): {p:.3f}")
    print("  train kept:", _stats(tk))
    print("  TEST  kept:", _stats(sk), "   <-- the number that matters")
    g, l = sk.R[sk.R > 0].sum(), abs(sk.R[sk.R <= 0].sum())
    pf = g / l if l else float("inf")
    print()
    if p < 0.05 and pf > 1.3 and len(sk) >= 30:
        print("VERDICT: possible edge (passed significance + out-of-sample). Verify on other assets/periods before trusting.")
    else:
        print("VERDICT: no robust edge found. The best-looking feature is consistent with chance and/or failed on test data.")
    print("Saved: research_trades.csv")


# ----------------------------------------------------------------- المراقب (تنبيهات)
def scan(a, cfg):
    last_alert = None
    while True:
        df = load_data(a)
        eng = Engine(df, cfg)
        sig = None
        for i in range(len(df)):
            sig = eng.process_bar(i)
        ts = df.index[-1]
        if sig and sig["bar"] == len(df) - 1 and ts != last_alert:
            last_alert = ts
            print(f"[{ts}] SIGNAL {sig['side'].upper()} | neckline {sig['neck']:.4f} | "
                  f"stop {sig['stop']:.4f} | target {sig['target']:.4f} | R:R {sig['rr']}")
        else:
            print(f"[{ts}] no signal")
        if not a.loop:
            break
        time.sleep(a.loop)


# ----------------------------------------------------------------- الواجهة
def main():
    ap = argparse.ArgumentParser(description="Faisal pattern bot")
    ap.add_argument("mode", choices=["backtest", "scan", "research"])
    ap.add_argument("--demo", action="store_true", help="synthetic data for testing")
    ap.add_argument("--csv")
    ap.add_argument("--ccxt", nargs=2, metavar=("EXCHANGE", "SYMBOL"))
    ap.add_argument("--yf", metavar="SYMBOL")
    ap.add_argument("--yf-list", help="research: comma-separated symbols, e.g. BTC-USD,ETH-USD,SPY")
    ap.add_argument("--tf", default="1h")
    ap.add_argument("--bars", type=int, default=5000)
    ap.add_argument("--period", default="2y")
    ap.add_argument("--loop", type=int, default=0, help="scan: repeat every N seconds")
    d = Config()
    ap.add_argument("--pivot-n", type=int, default=d.pivot_n)
    ap.add_argument("--left-lookback", type=int, default=d.left_lookback)
    ap.add_argument("--max-wait", type=int, default=d.max_wait)
    ap.add_argument("--stop", choices=["base", "mid"], default=d.stop_mode)
    ap.add_argument("--min-rr", type=float, default=d.min_rr)
    ap.add_argument("--min-height", type=float, default=d.min_height_pct)
    ap.add_argument("--max-hold", type=int, default=d.max_hold)
    ap.add_argument("--risk", type=float, default=d.risk_pct)
    ap.add_argument("--fee-bps", type=float, default=d.fee_bps)
    ap.add_argument("--equity", type=float, default=d.equity)
    ap.add_argument("--no-short", action="store_true")
    ap.add_argument("--trend-ema", type=int, default=d.trend_ema, help="trend filter: EMA length (0=off)")
    ap.add_argument("--trend-slope", type=int, default=d.trend_slope_bars)
    ap.add_argument("--min-atr", type=float, default=d.min_atr, help="min pattern height as multiple of ATR14 (0=off)")
    ap.add_argument("--flex", action="store_true", help="lecturer-style: lowest low in window + highest peak between")
    ap.add_argument("--max-width", type=int, default=d.max_width)
    ap.add_argument("--list", action="store_true", help="backtest: print every trade with base/neckline/target levels")
    ap.add_argument("--oos", action="store_true", help="report first 70%% (in-sample) and last 30%% (out-of-sample) separately")
    a = ap.parse_args()

    cfg = Config(pivot_n=a.pivot_n, left_lookback=a.left_lookback, max_wait=a.max_wait, stop_mode=a.stop,
                 min_rr=a.min_rr, min_height_pct=a.min_height, max_hold=a.max_hold, risk_pct=a.risk,
                 fee_bps=a.fee_bps, allow_short=not a.no_short, equity=a.equity,
                 trend_ema=a.trend_ema, trend_slope_bars=a.trend_slope, min_atr=a.min_atr,
                 flex=a.flex, max_width=a.max_width)
    if a.mode == "research":
        research(a, cfg)
    elif a.mode == "scan":
        scan(a, cfg)
    else:
        df = load_data(a)
        if a.oos:
            cut = int(len(df) * 0.7)
            for name, part in (("IN-SAMPLE (first 70%)", df.iloc[:cut]), ("OUT-OF-SAMPLE (last 30%)", df.iloc[cut:])):
                report(backtest(part, cfg), cfg, part, name)
        else:
            tr = backtest(df, cfg)
            if a.list and tr:
                t = pd.DataFrame(tr)
                t["open_time"] = pd.to_datetime(t.open_time).dt.strftime("%Y-%m-%d")
                t["lvl"] = t.apply(lambda r: f"{r.stop:.2f}/{r.neck:.2f}/{r.target:.2f}", axis=1)
                print("base(stop) / neckline / target")
                print(t[["open_time", "side", "lvl", "reason"]].to_string(index=False))
            report(tr, cfg, df)


if __name__ == "__main__":
    main()
