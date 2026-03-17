"""
策略实时信号引擎
基于最近 N 天行情数据，用 pandas 计算各策略的指标值和当前信号，无需 backtrader。
"""
import pandas as pd
import numpy as np
from datetime import date, timedelta
from loguru import logger
from data_fetcher import DataFetcher

_fetcher = DataFetcher()

# ============================================================
# 指标计算工具
# ============================================================

def _sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def _macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast   = _ema(series, fast)
    ema_slow   = _ema(series, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    hist        = macd_line - signal_line
    return macd_line, signal_line, hist

def _bollinger(series: pd.Series, period=20, dev=2.0):
    mid  = _sma(series, period)
    std  = series.rolling(period).std()
    upper = mid + dev * std
    lower = mid - dev * std
    return upper, mid, lower

def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ============================================================
# 各策略信号计算
# ============================================================

def _signal_dual_ma(df: pd.DataFrame, fast=10, slow=30):
    close     = df["close"]
    fast_ma   = _sma(close, fast)
    slow_ma   = _sma(close, slow)
    cross     = fast_ma - slow_ma
    prev_cross = cross.shift(1)

    # 当前信号
    if cross.iloc[-1] > 0 and prev_cross.iloc[-1] <= 0:
        signal = "BUY"
    elif cross.iloc[-1] < 0 and prev_cross.iloc[-1] >= 0:
        signal = "SELL"
    elif cross.iloc[-1] > 0:
        signal = "HOLD_LONG"   # 快线在上，持多
    else:
        signal = "HOLD_CASH"   # 快线在下，空仓

    # 近期信号历史（最近 60 条中每次穿越点）
    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1: break
        c, pc = cross.iloc[idx], cross.iloc[idx - 1]
        if c > 0 and pc <= 0:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "BUY",  "price": round(float(close.iloc[idx]), 2)})
        elif c < 0 and pc >= 0:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "SELL", "price": round(float(close.iloc[idx]), 2)})

    return {
        "signal": signal,
        "indicators": {
            f"MA{fast}":  round(float(fast_ma.iloc[-1]), 3) if not np.isnan(fast_ma.iloc[-1]) else None,
            f"MA{slow}":  round(float(slow_ma.iloc[-1]), 3) if not np.isnan(slow_ma.iloc[-1]) else None,
            "收盘价":      round(float(close.iloc[-1]), 3),
            "差值(快-慢)": round(float(cross.iloc[-1]), 3) if not np.isnan(cross.iloc[-1]) else None,
        },
        "signal_history": history[:10],
        "strategy_desc": f"双均线（MA{fast} / MA{slow}）：快线上穿慢线买入，下穿卖出",
    }


def _signal_rsi(df: pd.DataFrame, period=14, oversold=30, overbought=70):
    close = df["close"]
    rsi   = _rsi(close, period)
    cur   = float(rsi.iloc[-1])
    prev  = float(rsi.iloc[-2]) if len(rsi) >= 2 else cur

    if cur < oversold and prev >= oversold:
        signal = "BUY"
    elif cur > overbought and prev <= overbought:
        signal = "SELL"
    elif cur < oversold:
        signal = "HOLD_LONG"
    elif cur > overbought:
        signal = "HOLD_CASH"
    else:
        signal = "NEUTRAL"

    history = []
    for i in range(1, min(60, len(rsi))):
        idx = len(rsi) - i
        if idx < 1: break
        c, pc = float(rsi.iloc[idx]), float(rsi.iloc[idx-1])
        if c < oversold and pc >= oversold:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "BUY",  "price": round(float(close.iloc[idx]), 2), "rsi": round(c, 1)})
        elif c > overbought and pc <= overbought:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "SELL", "price": round(float(close.iloc[idx]), 2), "rsi": round(c, 1)})

    return {
        "signal": signal,
        "indicators": {
            f"RSI({period})": round(cur, 2),
            "超卖线":          oversold,
            "超买线":          overbought,
            "收盘价":          round(float(close.iloc[-1]), 3),
        },
        "signal_history": history[:10],
        "strategy_desc": f"RSI({period})：低于 {oversold} 超卖买入，高于 {overbought} 超买卖出",
    }


def _signal_macd(df: pd.DataFrame, fast=12, slow=26, signal_period=9):
    close = df["close"]
    macd_line, signal_line, hist = _macd(close, fast, slow, signal_period)

    cross     = macd_line - signal_line
    prev_cross = cross.shift(1)

    if cross.iloc[-1] > 0 and prev_cross.iloc[-1] <= 0:
        sig = "BUY"
    elif cross.iloc[-1] < 0 and prev_cross.iloc[-1] >= 0:
        sig = "SELL"
    elif cross.iloc[-1] > 0:
        sig = "HOLD_LONG"
    else:
        sig = "HOLD_CASH"

    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1: break
        c, pc = cross.iloc[idx], cross.iloc[idx-1]
        if c > 0 and pc <= 0:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "BUY",  "price": round(float(close.iloc[idx]), 2)})
        elif c < 0 and pc >= 0:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "SELL", "price": round(float(close.iloc[idx]), 2)})

    return {
        "signal": sig,
        "indicators": {
            "MACD":   round(float(macd_line.iloc[-1]), 4)  if not np.isnan(macd_line.iloc[-1])  else None,
            "Signal": round(float(signal_line.iloc[-1]), 4) if not np.isnan(signal_line.iloc[-1]) else None,
            "Hist":   round(float(hist.iloc[-1]), 4)       if not np.isnan(hist.iloc[-1])        else None,
            "收盘价":  round(float(close.iloc[-1]), 3),
        },
        "signal_history": history[:10],
        "strategy_desc": f"MACD（{fast}/{slow}/{signal_period}）：MACD 线上穿 Signal 线买入，下穿卖出",
    }


def _signal_bollinger(df: pd.DataFrame, period=20, dev=2.0):
    close = df["close"]
    upper, mid, lower = _bollinger(close, period, dev)

    cur   = float(close.iloc[-1])
    u, m, l = float(upper.iloc[-1]), float(mid.iloc[-1]), float(lower.iloc[-1])
    prev  = float(close.iloc[-2]) if len(close) >= 2 else cur
    pu    = float(upper.iloc[-2])
    pl    = float(lower.iloc[-2])

    if prev >= pl and cur < l:
        sig = "BUY"
    elif prev <= pu and cur > u:
        sig = "SELL"
    elif cur < m:
        sig = "HOLD_LONG"
    else:
        sig = "HOLD_CASH"

    # 带宽百分比（衡量波动率）
    bw = round((u - l) / m * 100, 2) if m else None
    # %B 位置
    pct_b = round((cur - l) / (u - l) * 100, 1) if (u - l) else None

    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1: break
        c  = float(close.iloc[idx])
        pc = float(close.iloc[idx-1])
        uu = float(upper.iloc[idx])
        ll = float(lower.iloc[idx])
        puu = float(upper.iloc[idx-1])
        pll = float(lower.iloc[idx-1])
        if pc >= pll and c < ll:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "BUY",  "price": round(c, 2)})
        elif pc <= puu and c > uu:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "SELL", "price": round(c, 2)})

    return {
        "signal": sig,
        "indicators": {
            "上轨":   round(u, 3),
            "中轨":   round(m, 3),
            "下轨":   round(l, 3),
            "收盘价":  round(cur, 3),
            "带宽%":  bw,
            "%B位置": pct_b,
        },
        "signal_history": history[:10],
        "strategy_desc": f"布林带（{period}日，{dev}σ）：跌破下轨买入，突破上轨卖出",
    }


def _signal_momentum(df: pd.DataFrame, period: int = 20, threshold: float = 0.03):
    """动量策略信号：过去 period 日收益率 > threshold 则看多"""
    close = df["close"]
    roc   = close.pct_change(period)   # 区间收益率（小数）
    cur   = float(roc.iloc[-1]) if not np.isnan(roc.iloc[-1]) else 0.0
    prev  = float(roc.iloc[-2]) if len(roc) >= 2 and not np.isnan(roc.iloc[-2]) else cur

    if cur > threshold and prev <= threshold:
        signal = "BUY"
    elif cur < 0 and prev >= 0:
        signal = "SELL"
    elif cur > threshold:
        signal = "HOLD_LONG"
    elif cur < 0:
        signal = "HOLD_CASH"
    else:
        signal = "NEUTRAL"

    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1: break
        c  = float(roc.iloc[idx])  if not np.isnan(roc.iloc[idx])   else 0.0
        pc = float(roc.iloc[idx-1]) if not np.isnan(roc.iloc[idx-1]) else 0.0
        if c > threshold and pc <= threshold:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "BUY",  "price": round(float(close.iloc[idx]), 2), "momentum": f"{c*100:.1f}%"})
        elif c < 0 and pc >= 0:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "SELL", "price": round(float(close.iloc[idx]), 2), "momentum": f"{c*100:.1f}%"})

    return {
        "signal": signal,
        "indicators": {
            f"动量({period}日)": f"{cur*100:.2f}%",
            "阈值":              f"{threshold*100:.1f}%",
            "收盘价":             round(float(close.iloc[-1]), 3),
            f"N日前收盘":         round(float(close.iloc[-period-1]), 3) if len(close) > period else None,
        },
        "signal_history": history[:10],
        "strategy_desc": f"动量策略（{period}日）：{period}日涨幅 > {threshold*100:.0f}% 买入，动量转负卖出",
    }


def _signal_boll_rsi(df: pd.DataFrame, bb_period=20, bb_dev=2.0, rsi_period=14, rsi_buy=35, rsi_sell=65):
    """布林带 + RSI 组合策略信号"""
    close = df["close"]
    upper, mid, lower = _bollinger(close, bb_period, bb_dev)
    rsi_val = _rsi(close, rsi_period)

    cur_price = float(close.iloc[-1])
    cur_rsi   = float(rsi_val.iloc[-1])
    prev_price = float(close.iloc[-2]) if len(close) >= 2 else cur_price
    prev_rsi   = float(rsi_val.iloc[-2]) if len(rsi_val) >= 2 else cur_rsi

    u, m, l = float(upper.iloc[-1]), float(mid.iloc[-1]), float(lower.iloc[-1])
    pu = float(upper.iloc[-2]) if len(upper) >= 2 else u
    pl = float(lower.iloc[-2]) if len(lower) >= 2 else l

    # 双重确认买入：价格触下轨 且 RSI 超卖
    if cur_price < l and cur_rsi < rsi_buy:
        signal = "BUY"
    # 单条件卖出：价格触上轨 或 RSI 超买
    elif cur_price > u or cur_rsi > rsi_sell:
        signal = "SELL"
    elif cur_price < m:
        signal = "HOLD_LONG"
    else:
        signal = "HOLD_CASH"

    bw    = round((u - l) / m * 100, 2) if m else None
    pct_b = round((cur_price - l) / (u - l) * 100, 1) if (u - l) else None

    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1: break
        c   = float(close.iloc[idx])
        r   = float(rsi_val.iloc[idx]) if not np.isnan(rsi_val.iloc[idx]) else 50.0
        ll  = float(lower.iloc[idx])
        uu  = float(upper.iloc[idx])
        if c < ll and r < rsi_buy:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "BUY",  "price": round(c, 2), "rsi": round(r, 1)})
        elif c > uu or r > rsi_sell:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "SELL", "price": round(c, 2), "rsi": round(r, 1)})

    return {
        "signal": signal,
        "indicators": {
            "上轨":            round(u, 3),
            "中轨":            round(m, 3),
            "下轨":            round(l, 3),
            f"RSI({rsi_period})": round(cur_rsi, 2),
            "收盘价":          round(cur_price, 3),
            "带宽%":          bw,
            "%B位置":         pct_b,
        },
        "signal_history": history[:10],
        "strategy_desc": f"布林带({bb_period}日)+RSI({rsi_period})：价格触下轨且RSI<{rsi_buy}买入；触上轨或RSI>{rsi_sell}卖出",
    }


def _signal_atr_turtle(df: pd.DataFrame, entry_period=20, exit_period=10, atr_period=14, atr_mult=2.0):
    """ATR 海龟跟踪止损策略信号"""
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]

    highest = high.rolling(entry_period).max()
    lowest  = low.rolling(exit_period).min()
    atr_val = _atr(df, atr_period)

    cur_price = float(close.iloc[-1])
    cur_high  = float(highest.iloc[-1])   # 含今日，用 [-2] 做突破判断（昨日最高）
    prev_high = float(highest.iloc[-2]) if len(highest) >= 2 else cur_high
    cur_low   = float(lowest.iloc[-1])
    cur_atr   = float(atr_val.iloc[-1]) if not np.isnan(atr_val.iloc[-1]) else 0.0

    # 突破判断：今日收盘突破昨日 entry_period 日最高价
    breakout = cur_price >= prev_high

    # 动态止损线（假设从最近突破高点回算）
    # 找最近一次突破点
    stop_loss = None
    entry_ref = None
    for i in range(len(df) - 1, max(len(df) - 60, 0), -1):
        if i < 1: break
        ph = float(highest.iloc[i - 1])
        cp = float(close.iloc[i])
        if cp >= ph:
            entry_ref = cp
            atr_at_entry = float(atr_val.iloc[i]) if not np.isnan(atr_val.iloc[i]) else cur_atr
            stop_loss = round(entry_ref - atr_mult * atr_at_entry, 3)
            break

    if breakout:
        signal = "BUY"
    elif stop_loss is not None and cur_price < stop_loss:
        signal = "SELL"
    elif stop_loss is not None and cur_price < cur_low:
        signal = "SELL"
    elif entry_ref is not None and cur_price >= entry_ref:
        signal = "HOLD_LONG"
    else:
        signal = "NEUTRAL"

    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1: break
        c  = float(close.iloc[idx])
        ph = float(highest.iloc[idx - 1]) if idx >= 1 else c
        pl = float(lowest.iloc[idx])
        at = float(atr_val.iloc[idx]) if not np.isnan(atr_val.iloc[idx]) else 0.0
        if c >= ph:
            history.append({"date": str(df["date"].iloc[idx]), "signal": "BUY",  "price": round(c, 2), "atr": round(at, 3)})

    return {
        "signal": signal,
        "indicators": {
            f"{entry_period}日最高价": round(prev_high, 3),
            f"{exit_period}日最低价":  round(cur_low, 3),
            f"ATR({atr_period})":     round(cur_atr, 3),
            "动态止损线":              stop_loss,
            "收盘价":                  round(cur_price, 3),
        },
        "signal_history": history[:10],
        "strategy_desc": f"ATR海龟（突破{entry_period}日高点买入，跌破止损线={atr_mult}×ATR 或{exit_period}日低点卖出）",
    }


# ============================================================
# 策略路由
# ============================================================
_STRATEGY_FUNCS = {
    "dual_ma":    _signal_dual_ma,
    "rsi":        _signal_rsi,
    "macd":       _signal_macd,
    "bollinger":  _signal_bollinger,
    "momentum":   _signal_momentum,
    "boll_rsi":   _signal_boll_rsi,
    "atr_turtle": _signal_atr_turtle,
}


def calc_signal(symbol: str, market: str, strategy: str) -> dict:
    """
    拉取最近 180 天数据，计算策略的当前信号。
    返回 dict，包含 signal / indicators / signal_history / last_price / update_time
    """
    end_date   = date.today().isoformat()
    start_date = (date.today() - timedelta(days=180)).isoformat()

    try:
        if market == "cn":
            df = _fetcher.get_cn_stock(symbol, start_date, end_date)
        elif market == "hk":
            df = _fetcher.get_hk_stock(symbol, start_date, end_date)
        elif market == "us":
            df = _fetcher.get_us_stock(symbol, start_date, end_date)
        else:
            return {"error": f"不支持的市场: {market}"}
    except Exception as e:
        return {"error": f"数据获取异常: {e}"}

    if df.empty or len(df) < 30:
        return {"error": f"数据不足（{len(df)} 条），无法计算信号，请确认代码和市场是否正确"}

    df = df.reset_index()

    func = _STRATEGY_FUNCS.get(strategy)
    if not func:
        return {"error": f"不支持的策略: {strategy}"}

    try:
        result = func(df)
    except Exception as e:
        logger.exception("信号计算异常")
        return {"error": f"信号计算异常: {e}"}

    result.update({
        "symbol":      symbol,
        "market":      market,
        "strategy":    strategy,
        "last_price":  round(float(df["close"].iloc[-1]), 3),
        "last_date":   str(df["date"].iloc[-1]),
        "data_count":  len(df),
        "update_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    return result
