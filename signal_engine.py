"""
策略实时信号引擎 v14
与 strategies.py (v14) 完全对齐，确保回测与实时信号逻辑一致。

v14 新增（P0级改进 - 基于创业板10股10年诊断）：
  14. RSI策略：ADX>=15过滤 + 量比>=0.80确认 + 趋势收紧EMA60*0.92 + ATR止损1.8x
  15. 布林带策略：ADX>=15过滤 + 量比>=0.80确认 + ATR止损1.3x
  16. 布林RSI策略：ADX>=15过滤 + 量比>=0.80确认 + ATR止损1.3x
  17. 动量策略：20日涨幅>50%禁止入场 + ATR%>6%禁止入场

v13 新增：
  12. 组合策略完全重构：评分体系+事件驱动+多级过滤（与strategies.py对齐）
  13. v13: 反转策略动态门槛（震荡市单信号+趋势确认可入场）

v5 继承清单（8个独立策略信号函数）：
  1. 双均线: EMA(10/30) + ADX>20 + 慢线>EMA60 + EMA200熊市空仓
  2. RSI: 超卖35/超买65 + EMA60趋势过滤(price>EMA60*0.92) + RSI拐头 + 阳线 + ADX>=15 + 量比>=0.80
  3. MACD: 零轴过滤 + EMA60确认 + EMA200熊市 + EMA60*0.97止损
  4. 布林带: 触下轨+RSI<40+RSI拐头+阳线 + ADX>=15+量比>=0.80 + ATR止损1.3x
  5. 布林+RSI: 触下轨+RSI<35+RSI拐头+阳线 + ADX>=15+量比>=0.80 + ATR止损1.3x
  6. 动量: ROC突破瞬间事件驱动 + 涨幅<=50% + ATR%<=6% + EMA60趋势 + EMA200熊市
  7. 海龟: 突破+阳线+EMA60+EMA200熊市 + 追踪止损8%
  8. 回调: EMA20/60/200多头+回调3~15%+阳线+ADX>20

v6 新增：
  9. calc_market_regime()：查询当前市场状态

v11 新增：
  10. 所有策略加入涨跌停过滤提示
  11. 所有策略加入隔夜跳空过滤提示
"""
import pandas as pd
import numpy as np
from datetime import date, timedelta
from loguru import logger
from data_fetcher import DataFetcher

_fetcher = DataFetcher()


def normalize_market(market: str) -> str:
    """细分市场值映射到标准市场代码（shsz/gem/star → cn）"""
    _MAPPING = {
        'shsz': 'cn', 'gem': 'cn', 'star': 'cn', 'cn': 'cn',
        'hk': 'hk', 'us': 'us',
    }
    return _MAPPING.get(market, 'cn')


# ============================================================
# A股适配辅助函数（与 strategies.py v11 对齐）
# ============================================================

def _is_limit_up(price, high):
    """涨停板检测：收盘价接近最高价（±0.2%容差）"""
    if high <= 0:
        return False
    return price >= high * 0.998


def _is_limit_down(price, low):
    """跌停板检测：收盘价接近最低价（±0.2%容差）"""
    if low <= 0:
        return False
    return price <= low * 1.002


def _overnight_gap_risk(open_price, prev_close):
    """隔夜跳空风险检测：返回跳空幅度（正数=向上跳空）"""
    if prev_close <= 0:
        return 0.0
    return abs(open_price - prev_close) / prev_close


# ============================================================
# 指标计算工具
# ============================================================

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(lower=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = 100 - (100 / (1 + rs))
    return rsi.fillna(50)  # 数据不足时默认中性值50

def _macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast   = _ema(series, fast)
    ema_slow   = _ema(series, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    hist        = macd_line - signal_line
    return macd_line, signal_line, hist

def _bollinger(series: pd.Series, period=20, dev=2.0):
    mid  = series.rolling(period).mean()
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

def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """简化 ADX 计算，与 backtrader 的 ADX 足够接近用于信号判断"""
    high, low, close = df["high"], df["low"], df["close"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    plus_dm = high - prev_high
    minus_dm = prev_low - low
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr.replace(0, np.nan))

    di_diff = (plus_di - minus_di).abs()
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * di_diff / di_sum
    adx = dx.rolling(period).mean()
    return adx


# ============================================================
# 通用函数（与 strategies.py 完全对齐）
# ============================================================

def _market_env(price, ema200):
    """根据 EMA200 判断市场环境（与 strategies.py 完全一致）"""
    if price > ema200 * 1.10:
        return "bull"
    elif price < ema200 * 0.90:
        return "bear"
    else:
        return "neutral"


def _dynamic_atr_stop(base_mult, atr_pct):
    """趋势策略ATR止损：高波动收紧×0.7，低波动放宽×1.3"""
    if atr_pct > 0.04:
        return base_mult * 0.7
    elif atr_pct > 0.025:
        return base_mult * 1.0
    else:
        return base_mult * 1.3


def _dynamic_atr_stop_reversal(base_mult, atr_pct):
    """反转策略ATR止损：高波动放宽×1.3，低波动收紧×0.8"""
    if atr_pct > 0.04:
        return base_mult * 1.3
    elif atr_pct > 0.025:
        return base_mult * 1.0
    else:
        return base_mult * 0.8


def _add_market_warnings(df, result):
    """v11: 为信号结果添加涨跌停/跳空过滤提示"""
    if len(df) < 2:
        return
    price = float(df["close"].iloc[-1])
    high = float(df["high"].iloc[-1])
    low = float(df["low"].iloc[-1])
    open_price = float(df["open"].iloc[-1])
    prev_close = float(df["close"].iloc[-2])

    warnings = []
    if _is_limit_up(price, high):
        warnings.append("⚠️ 当前涨停，信号仅供参考（实际可能无法成交）")
    if _is_limit_down(price, low):
        warnings.append("⚠️ 当前跌停，不建议买入")
    gap = _overnight_gap_risk(open_price, prev_close)
    if gap > 0.03:
        warnings.append(f"⚠️ 隔夜跳空{gap*100:.1f}%，信号可靠性降低")

    if warnings:
        result["signal_warning"] = " ".join(warnings)


# ============================================================
# 策略1：双均线信号 v5 + v11过滤
# ============================================================
def _signal_dual_ma(df: pd.DataFrame):
    """v5: EMA(10/30) + ADX>20 + 慢线>EMA60 + EMA200熊市空仓"""
    close = df["close"]
    fast_ma = _ema(close, 10)
    slow_ma = _ema(close, 30)
    ema60   = _ema(close, 60)
    ema200  = _ema(close, 200)
    adx     = _adx(df, 14)

    cross = fast_ma - slow_ma
    prev_cross = cross.shift(1)

    price = float(close.iloc[-1])
    fast_val = float(fast_ma.iloc[-1]) if not np.isnan(fast_ma.iloc[-1]) else None
    slow_val = float(slow_ma.iloc[-1]) if not np.isnan(slow_ma.iloc[-1]) else None
    trend_val = float(ema60.iloc[-1]) if not np.isnan(ema60.iloc[-1]) else None
    env_val = float(ema200.iloc[-1]) if not np.isnan(ema200.iloc[-1]) else None
    adx_val = float(adx.iloc[-1]) if not np.isnan(adx.iloc[-1]) else 0

    # 市场环境
    env_tag = _market_env(price, env_val) if env_val else "neutral"

    # 入场条件：金叉 + ADX>20 + 慢线>EMA60 + 非熊市
    golden_cross = (cross.iloc[-1] > 0 and prev_cross.iloc[-1] <= 0)
    death_cross = (cross.iloc[-1] < 0 and prev_cross.iloc[-1] >= 0)
    can_buy = (adx_val > 20 and slow_val and trend_val and slow_val > trend_val and env_tag != "bear")

    if golden_cross and can_buy:
        signal = "BUY"
    elif death_cross:
        signal = "SELL"
    elif cross.iloc[-1] > 0:
        signal = "HOLD_LONG"
    else:
        signal = "HOLD_CASH"

    # 近期信号历史
    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1:
            break
        c, pc = float(cross.iloc[idx]), float(cross.iloc[idx - 1])
        if c > 0 and pc <= 0:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "BUY",
                "price": round(float(close.iloc[idx]), 2)
            })
        elif c < 0 and pc >= 0:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "SELL",
                "price": round(float(close.iloc[idx]), 2)
            })

    # 条件检查状态
    conditions = {
        "快线>慢线": "✅" if cross.iloc[-1] > 0 else "❌",
        f"ADX>{20}": "✅" if adx_val > 20 else "❌",
        "慢线>EMA60": "✅" if (slow_val and trend_val and slow_val > trend_val) else "❌",
        "非熊市": "✅" if env_tag != "bear" else "❌",
    }

    result = {
        "signal": signal,
        "indicators": {
            "EMA10":   round(fast_val, 3) if fast_val else None,
            "EMA30":   round(slow_val, 3) if slow_val else None,
            "EMA60":   round(trend_val, 3) if trend_val else None,
            "EMA200":  round(env_val, 3) if env_val else None,
            "ADX(14)": round(adx_val, 1),
            "市场环境": env_tag,
            "收盘价":   round(price, 3),
        },
        "conditions": conditions,
        "signal_history": history[:10],
        "strategy_desc": f"双均线v5（EMA10/30 + ADX>20 + 慢线>EMA60 + 熊市空仓）",
    }
    _add_market_warnings(df, result)
    return result


# ============================================================
# 策略2：RSI 超买超卖信号 v14 + v11过滤
# ============================================================
def _signal_rsi(df: pd.DataFrame):
    """v14: RSI(14)超卖35/超买65 + EMA60趋势过滤(price>EMA60*0.92) + RSI拐头+阳线确认 + ADX>=15 + 量比>=0.80"""
    close = df["close"]
    open_col = df["open"]
    volume  = df["volume"]
    rsi   = _rsi(close, 14)
    ema60 = _ema(close, 60)
    adx   = _adx(df, 14)
    vol_ma = volume.rolling(20).mean()

    cur   = float(rsi.iloc[-1])
    prev  = float(rsi.iloc[-2]) if len(rsi) >= 2 else cur
    price = float(close.iloc[-1])
    open_val = float(open_col.iloc[-1])
    trend = float(ema60.iloc[-1]) if not np.isnan(ema60.iloc[-1]) else price
    adx_val = float(adx.iloc[-1]) if not np.isnan(adx.iloc[-1]) else 0
    vol_ratio = float(volume.iloc[-1] / vol_ma.iloc[-1]) if not np.isnan(vol_ma.iloc[-1]) and vol_ma.iloc[-1] > 0 else 0

    # v14: 趋势过滤收紧 0.88→0.92
    in_trend = price > trend * 0.92

    # v14: ADX趋势强度过滤
    adx_ok = adx_val >= 15

    # v14: 量能确认
    vol_ok = vol_ratio >= 0.80

    # v8: RSI拐头回升 + 阳线确认
    rsi_turning = cur > prev
    is_bull_candle = price >= open_val

    # 入场：RSI超卖 + 趋势过滤 + 拐头 + 阳线 + v14:ADX + v14:量能
    if cur < 35 and prev >= 35 and in_trend and rsi_turning and is_bull_candle and adx_ok and vol_ok:
        signal = "BUY"
    elif cur > 65 and prev <= 65:
        signal = "SELL"
    elif cur < 35 and in_trend:
        signal = "HOLD_LONG"
    elif cur > 65:
        signal = "HOLD_CASH"
    else:
        signal = "NEUTRAL"

    history = []
    for i in range(1, min(60, len(rsi))):
        idx = len(df) - i
        if idx < 1:
            break
        c, pc = float(rsi.iloc[idx]), float(rsi.iloc[idx - 1])
        o_val = float(open_col.iloc[idx]) if idx < len(open_col) else 0
        cl_val = float(close.iloc[idx])
        a_val = float(adx.iloc[idx]) if not np.isnan(adx.iloc[idx]) else 0
        vr = float(volume.iloc[idx] / vol_ma.iloc[idx]) if not np.isnan(vol_ma.iloc[idx]) and vol_ma.iloc[idx] > 0 else 0
        # v14: 历史信号也需要ADX+量能确认
        if c < 35 and pc >= 35 and c > pc and cl_val >= o_val and a_val >= 15 and vr >= 0.80:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "BUY",
                "price": round(float(close.iloc[idx]), 2),
                "rsi": round(c, 1)
            })
        elif c > 65 and pc <= 65:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "SELL",
                "price": round(float(close.iloc[idx]), 2),
                "rsi": round(c, 1)
            })

    conditions = {
        f"RSI<{35}": "✅" if cur < 35 else "❌",
        "EMA60趋势": "✅" if in_trend else "❌",
        "RSI拐头(>前日)": "✅" if rsi_turning else "❌",
        "阳线确认": "✅" if is_bull_candle else "❌",
        "ADX>=15": "✅" if adx_ok else "❌",
        "量比>=0.80": "✅" if vol_ok else "❌",
    }

    result = {
        "signal": signal,
        "indicators": {
            "RSI(14)":  round(cur, 2),
            "超卖线":    35,
            "超买线":    65,
            "EMA60":    round(trend, 3),
            "EMA60*0.92": round(trend * 0.92, 3),
            "ADX(14)":   round(adx_val, 2),
            "量比(20日均量)": round(vol_ratio, 2),
            "收盘价":    round(price, 3),
        },
        "conditions": conditions,
        "signal_history": history[:10],
        "strategy_desc": f"RSI(14) v14（超卖35+EMA60*0.92+ADX>=15+量比>=0.80+RSI拐头+阳线）",
    }
    if not in_trend and cur < 35:
        result["signal_warning"] = f"RSI已超卖但价格低于EMA60×92%（{round(trend*0.92,2)}），趋势过滤禁止开仓"
    if not adx_ok and cur < 35:
        result.setdefault("signal_warning", "")
        if result["signal_warning"]:
            result["signal_warning"] += "；"
        result["signal_warning"] += f"ADX={adx_val:.1f}<15，趋势强度不足禁止开仓"
    if not vol_ok and cur < 35:
        result.setdefault("signal_warning", "")
        if result["signal_warning"]:
            result["signal_warning"] += "；"
        result["signal_warning"] += f"量比={vol_ratio:.2f}<0.80，量能不足禁止开仓"
    _add_market_warnings(df, result)
    return result


# ============================================================
# 策略3：MACD 信号 v5 + v11过滤
# ============================================================
def _signal_macd(df: pd.DataFrame):
    """v5: MACD零轴过滤 + EMA60确认 + EMA200熊市空仓 + EMA60*0.97止损"""
    close = df["close"]
    macd_line, signal_line, hist = _macd(close, 12, 26, 9)
    ema60  = _ema(close, 60)
    ema200 = _ema(close, 200)

    cross = macd_line - signal_line
    prev_cross = cross.shift(1)

    price = float(close.iloc[-1])
    macd_val = float(macd_line.iloc[-1]) if not np.isnan(macd_line.iloc[-1]) else None
    sig_val  = float(signal_line.iloc[-1]) if not np.isnan(signal_line.iloc[-1]) else None
    trend    = float(ema60.iloc[-1]) if not np.isnan(ema60.iloc[-1]) else price
    env      = float(ema200.iloc[-1]) if not np.isnan(ema200.iloc[-1]) else price

    env_tag = _market_env(price, env)

    golden_cross = (cross.iloc[-1] > 0 and prev_cross.iloc[-1] <= 0)
    death_cross = (cross.iloc[-1] < 0 and prev_cross.iloc[-1] >= 0)

    # 入场：金叉 + MACD>0 + 价格>EMA60 + 非熊市
    can_buy = (macd_val and macd_val > 0 and price > trend and env_tag != "bear")

    if golden_cross and can_buy:
        signal = "BUY"
    elif death_cross or price < trend * 0.97:
        signal = "SELL"
    elif cross.iloc[-1] > 0:
        signal = "HOLD_LONG"
    else:
        signal = "HOLD_CASH"

    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1:
            break
        c, pc = float(cross.iloc[idx]), float(cross.iloc[idx - 1])
        if c > 0 and pc <= 0:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "BUY",
                "price": round(float(close.iloc[idx]), 2)
            })
        elif c < 0 and pc >= 0:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "SELL",
                "price": round(float(close.iloc[idx]), 2)
            })

    conditions = {
        "MACD>0(零轴)": "✅" if (macd_val and macd_val > 0) else "❌",
        "价格>EMA60": "✅" if price > trend else "❌",
        "非熊市": "✅" if env_tag != "bear" else "❌",
        f"价格>EMA60×0.97({round(trend*0.97,2)})": "✅" if price > trend * 0.97 else "❌",
    }

    result = {
        "signal": signal,
        "indicators": {
            "MACD":   round(macd_val, 4) if macd_val else None,
            "Signal": round(sig_val, 4) if sig_val else None,
            "Hist":   round(float(hist.iloc[-1]), 4) if not np.isnan(hist.iloc[-1]) else None,
            "EMA60":  round(trend, 3),
            "EMA200": round(env, 3),
            "市场环境": env_tag,
            "收盘价":  round(price, 3),
        },
        "conditions": conditions,
        "signal_history": history[:10],
        "strategy_desc": f"MACD v5（零轴过滤 + EMA60确认 + 熊市空仓）",
    }
    _add_market_warnings(df, result)
    return result


# ============================================================
# 策略4：布林带信号 v14 + v11过滤
# ============================================================
def _signal_bollinger(df: pd.DataFrame):
    """v14: 触下轨 + RSI<40 + RSI拐头 + 阳线确认 + v14:ADX>=15 + 量比>=0.80 + ATR止损1.3x"""
    close = df["close"]
    open_col = df["open"]
    volume  = df["volume"]
    upper, mid, lower = _bollinger(close, 20, 2.0)
    rsi = _rsi(close, 14)
    atr = _atr(df, 14)
    adx = _adx(df, 14)
    vol_ma = volume.rolling(20).mean()

    cur   = float(close.iloc[-1])
    prev  = float(close.iloc[-2]) if len(close) >= 2 else cur
    open_val = float(open_col.iloc[-1])
    u, m, l = float(upper.iloc[-1]), float(mid.iloc[-1]), float(lower.iloc[-1])
    pu = float(upper.iloc[-2]) if len(upper) >= 2 else u
    pl = float(lower.iloc[-2]) if len(lower) >= 2 else l

    rsi_cur  = float(rsi.iloc[-1])
    rsi_prev = float(rsi.iloc[-2]) if len(rsi) >= 2 else rsi_cur
    atr_cur  = float(atr.iloc[-1]) if not np.isnan(atr.iloc[-1]) else 0
    atr_pct  = atr_cur / cur if cur > 0 else 0
    adx_val  = float(adx.iloc[-1]) if not np.isnan(adx.iloc[-1]) else 0
    vol_ratio = float(volume.iloc[-1] / vol_ma.iloc[-1]) if not np.isnan(vol_ma.iloc[-1]) and vol_ma.iloc[-1] > 0 else 0

    # 入场：触下轨(今日<下轨, 昨日>=下轨) + RSI<40 + RSI拐头 + v8:阳线确认 + v14:ADX+量能
    touch_lower = (prev >= pl and cur < l)
    rsi_oversold = rsi_cur < 40
    rsi_turning  = rsi_cur > rsi_prev
    is_bull_candle = cur >= open_val  # v8: 阳线确认
    adx_ok = adx_val >= 15           # v14: ADX过滤
    vol_ok = vol_ratio >= 0.80       # v14: 量能确认

    # v14: ATR止损 1.5x→1.3x
    dyn_mult = _dynamic_atr_stop_reversal(1.3, atr_pct)
    atr_stop = cur - dyn_mult * atr_cur

    if touch_lower and rsi_oversold and rsi_turning and is_bull_candle and adx_ok and vol_ok:
        signal = "BUY"
    elif prev <= pu and cur > u:
        signal = "SELL"
    elif cur < m and cur > l:
        signal = "HOLD_LONG"
    else:
        signal = "NEUTRAL"

    # 带宽百分比和%B位置
    bw = round((u - l) / m * 100, 2) if m else None
    pct_b = round((cur - l) / (u - l) * 100, 1) if (u - l) else None

    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1:
            break
        c  = float(close.iloc[idx])
        pc = float(close.iloc[idx - 1])
        o_val = float(open_col.iloc[idx]) if idx < len(open_col) else 0
        uu = float(upper.iloc[idx])
        ll = float(lower.iloc[idx])
        puu = float(upper.iloc[idx - 1]) if idx >= 1 else uu
        pll = float(lower.iloc[idx - 1]) if idx >= 1 else ll
        ri  = float(rsi.iloc[idx]) if not np.isnan(rsi.iloc[idx]) else 50
        rip = float(rsi.iloc[idx - 1]) if idx >= 1 and not np.isnan(rsi.iloc[idx - 1]) else 50
        a_val = float(adx.iloc[idx]) if not np.isnan(adx.iloc[idx]) else 0
        vr = float(volume.iloc[idx] / vol_ma.iloc[idx]) if not np.isnan(vol_ma.iloc[idx]) and vol_ma.iloc[idx] > 0 else 0
        # v14: 历史信号也需要ADX+量能确认
        if pc >= pll and c < ll and ri < 40 and ri > rip and c >= o_val and a_val >= 15 and vr >= 0.80:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "BUY",
                "price": round(c, 2),
                "rsi": round(ri, 1)
            })
        elif pc <= puu and c > uu:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "SELL",
                "price": round(c, 2)
            })

    conditions = {
        "触下轨": "✅" if touch_lower else "❌",
        "RSI<40": "✅" if rsi_oversold else "❌",
        "RSI拐头(>前日)": "✅" if rsi_turning else "❌",
        "阳线确认": "✅" if is_bull_candle else "❌",
        "ADX>=15": "✅" if adx_ok else "❌",
        "量比>=0.80": "✅" if vol_ok else "❌",
    }

    result = {
        "signal": signal,
        "indicators": {
            "上轨":     round(u, 3),
            "中轨":     round(m, 3),
            "下轨":     round(l, 3),
            "RSI(14)":  round(rsi_cur, 2),
            "ATR(14)":  round(atr_cur, 3),
            "ATR止损线": round(atr_stop, 3),
            "ADX(14)":  round(adx_val, 2),
            "量比(20日均量)": round(vol_ratio, 2),
            "收盘价":    round(cur, 3),
            "带宽%":    bw,
            "%B位置":   pct_b,
        },
        "conditions": conditions,
        "signal_history": history[:10],
        "strategy_desc": f"布林带v14（触下轨+RSI<40+ADX>=15+量比>=0.80+RSI拐头+阳线+ATR止损1.3x）",
    }
    _add_market_warnings(df, result)
    return result


# ============================================================
# 策略5：动量信号 v14 + v11事件驱动 + v11过滤
# ============================================================
def _signal_momentum(df: pd.DataFrame):
    """v14: ROC(15日)突破5%瞬间事件驱动 + v14:涨幅<=50%+ATR%<=6% + EMA60趋势 + EMA200熊市空仓"""
    close = df["close"]
    roc   = close.pct_change(15)
    ema60  = _ema(close, 60)
    ema200 = _ema(close, 200)
    atr    = _atr(df, 14)

    cur   = float(roc.iloc[-1]) if not np.isnan(roc.iloc[-1]) else 0.0
    prev  = float(roc.iloc[-2]) if len(roc) >= 2 and not np.isnan(roc.iloc[-2]) else cur
    price = float(close.iloc[-1])
    trend = float(ema60.iloc[-1]) if not np.isnan(ema60.iloc[-1]) else price
    env   = float(ema200.iloc[-1]) if not np.isnan(ema200.iloc[-1]) else price
    atr_cur = float(atr.iloc[-1]) if not np.isnan(atr.iloc[-1]) else 0
    atr_pct = atr_cur / price if price > 0 else 0

    env_tag = _market_env(price, env)

    # v11: 事件驱动 — 只在突破阈值瞬间触发（prev<=0.05 < cur>0.05）
    momentum_hit = (cur > 0.05 and prev <= 0.05)
    # v14: 涨幅过大过滤 + 极端波动过滤
    rise_ok = cur <= 0.50
    atr_ok = atr_pct <= 0.06
    can_buy = (price > trend and env_tag != "bear" and rise_ok and atr_ok)

    if momentum_hit and can_buy:
        signal = "BUY"
    elif cur < 0:
        signal = "SELL"
    elif cur > 0.05:
        signal = "HOLD_LONG"
    elif cur < 0:
        signal = "HOLD_CASH"
    else:
        signal = "NEUTRAL"

    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1:
            break
        c  = float(roc.iloc[idx])  if not np.isnan(roc.iloc[idx]) else 0.0
        pc = float(roc.iloc[idx - 1]) if not np.isnan(roc.iloc[idx - 1]) else 0.0
        p = float(close.iloc[idx])
        a = float(atr.iloc[idx]) if not np.isnan(atr.iloc[idx]) else 0
        ap = a / p if p > 0 else 0
        # v14: 历史信号也需要涨幅和ATR过滤
        if c > 0.05 and pc <= 0.05 and c <= 0.50 and ap <= 0.06:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "BUY",
                "price": round(p, 2),
                "momentum": f"{c * 100:.1f}%"
            })
        elif c < 0:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "SELL",
                "price": round(p, 2),
                "momentum": f"{c * 100:.1f}%"
            })

    conditions = {
        "动量突破5%(瞬间)": "✅" if momentum_hit else "❌",
        "当前动量": f"{cur * 100:.2f}%",
        "涨幅<=50%": "✅" if rise_ok else "❌",
        "ATR%<=6%": "✅" if atr_ok else "❌",
        "价格>EMA60": "✅" if price > trend else "❌",
        "非熊市": "✅" if env_tag != "bear" else "❌",
    }

    result = {
        "signal": signal,
        "indicators": {
            "动量(15日)": f"{cur * 100:.2f}%",
            "前日动量":   f"{prev * 100:.2f}%",
            "阈值":       "5.0%",
            "ATR%":      f"{atr_pct:.2%}",
            "EMA60":     round(trend, 3),
            "EMA200":    round(env, 3),
            "市场环境":   env_tag,
            "收盘价":     round(price, 3),
        },
        "conditions": conditions,
        "signal_history": history[:10],
        "strategy_desc": f"动量v14（ROC15突破5%+涨幅<=50%+ATR%<=6%+EMA60趋势+熊市空仓）",
    }
    _add_market_warnings(df, result)
    return result


# ============================================================
# 策略6：布林带 + RSI 信号 v14 + v11过滤
# ============================================================
def _signal_boll_rsi(df: pd.DataFrame):
    """v14: 触下轨+RSI<35+RSI拐头+阳线确认 + v14:ADX>=15+量比>=0.80 + ATR止损1.3x + 区分止盈止损"""
    close = df["close"]
    open_col = df["open"]
    volume  = df["volume"]
    upper, mid, lower = _bollinger(close, 20, 2.0)
    rsi_val = _rsi(close, 14)
    atr = _atr(df, 14)
    adx = _adx(df, 14)
    vol_ma = volume.rolling(20).mean()

    cur_price = float(close.iloc[-1])
    prev_price = float(close.iloc[-2]) if len(close) >= 2 else cur_price
    open_val = float(open_col.iloc[-1])
    cur_rsi   = float(rsi_val.iloc[-1])
    prev_rsi  = float(rsi_val.iloc[-2]) if len(rsi_val) >= 2 else cur_rsi

    u, m, l = float(upper.iloc[-1]), float(mid.iloc[-1]), float(lower.iloc[-1])
    pu = float(upper.iloc[-2]) if len(upper) >= 2 else u
    pl = float(lower.iloc[-2]) if len(lower) >= 2 else l

    atr_cur = float(atr.iloc[-1]) if not np.isnan(atr.iloc[-1]) else 0
    atr_pct = atr_cur / cur_price if cur_price > 0 else 0
    adx_val = float(adx.iloc[-1]) if not np.isnan(adx.iloc[-1]) else 0
    vol_ratio = float(volume.iloc[-1] / vol_ma.iloc[-1]) if not np.isnan(vol_ma.iloc[-1]) and vol_ma.iloc[-1] > 0 else 0

    # v14: ATR止损 1.5x→1.3x
    dyn_mult = _dynamic_atr_stop_reversal(1.3, atr_pct)
    atr_stop = cur_price - dyn_mult * atr_cur

    # v8: RSI拐头 + 阳线确认
    rsi_turning = cur_rsi > prev_rsi
    is_bull_candle = cur_price >= open_val
    adx_ok = adx_val >= 15           # v14: ADX过滤
    vol_ok = vol_ratio >= 0.80       # v14: 量能确认

    # 入场：触下轨(昨日>=下轨, 今日<下轨) + RSI<35 + v8:RSI拐头+阳线确认 + v14:ADX+量能
    touch_lower = (prev_price >= pl and cur_price < l and cur_rsi < 35
                   and rsi_turning and is_bull_candle and adx_ok and vol_ok)
    # 卖出：触上轨 或 RSI>65
    touch_upper = (prev_price <= pu and cur_price > u)
    rsi_overbought = cur_rsi > 65

    if touch_lower:
        signal = "BUY"
    elif touch_upper or rsi_overbought:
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
        if idx < 1:
            break
        c  = float(close.iloc[idx])
        pc = float(close.iloc[idx - 1]) if idx >= 1 else c
        o_val = float(open_col.iloc[idx]) if idx < len(open_col) else 0
        r  = float(rsi_val.iloc[idx]) if not np.isnan(rsi_val.iloc[idx]) else 50.0
        rp = float(rsi_val.iloc[idx - 1]) if idx >= 1 and not np.isnan(rsi_val.iloc[idx - 1]) else 50.0
        ll = float(lower.iloc[idx])
        uu = float(upper.iloc[idx])
        pll = float(lower.iloc[idx - 1]) if idx >= 1 else ll
        a_val = float(adx.iloc[idx]) if not np.isnan(adx.iloc[idx]) else 0
        vr = float(volume.iloc[idx] / vol_ma.iloc[idx]) if not np.isnan(vol_ma.iloc[idx]) and vol_ma.iloc[idx] > 0 else 0
        # v14: 历史信号也需要ADX+量能确认
        if pc >= pll and c < ll and r < 35 and r > rp and c >= o_val and a_val >= 15 and vr >= 0.80:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "BUY",
                "price": round(c, 2),
                "rsi": round(r, 1)
            })
        elif c > uu or r > 65:
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "SELL",
                "price": round(c, 2),
                "rsi": round(r, 1)
            })

    conditions = {
        "触下轨+RSI<35": "✅" if (prev_price >= pl and cur_price < l and cur_rsi < 35) else "❌",
        "RSI拐头(>前日)": "✅" if rsi_turning else "❌",
        "阳线确认": "✅" if is_bull_candle else "❌",
        "ADX>=15": "✅" if adx_ok else "❌",
        "量比>=0.80": "✅" if vol_ok else "❌",
        "触上轨": "✅" if touch_upper else "❌",
        "RSI>65(超买)": "✅" if rsi_overbought else "❌",
    }

    result = {
        "signal": signal,
        "indicators": {
            "上轨":            round(u, 3),
            "中轨":            round(m, 3),
            "下轨":            round(l, 3),
            "RSI(14)":        round(cur_rsi, 2),
            "ATR(14)":        round(atr_cur, 3),
            "ATR止损线":       round(atr_stop, 3),
            "ADX(14)":        round(adx_val, 2),
            "量比(20日均量)":  round(vol_ratio, 2),
            "收盘价":          round(cur_price, 3),
            "带宽%":          bw,
            "%B位置":         pct_b,
        },
        "conditions": conditions,
        "signal_history": history[:10],
        "strategy_desc": f"布林+RSI v14（触下轨+RSI<35+ADX>=15+量比>=0.80+RSI拐头+阳线+ATR止损1.3x）",
    }
    _add_market_warnings(df, result)
    return result


# ============================================================
# 策略7：ATR 海龟信号 v5 + v11过滤
# ============================================================
def _signal_atr_turtle(df: pd.DataFrame):
    """v5: 突破20日高点 + 阳线确认(close>=open) + EMA60趋势 + EMA200熊市 + 追踪止损8%"""
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]

    highest = high.rolling(20).max()
    lowest  = low.rolling(10).min()
    atr_val = _atr(df, 14)
    ema60   = _ema(close, 60)
    ema200  = _ema(close, 200)

    open_col = df["open"]  # 避免与内置 open 函数冲突

    cur_price = float(close.iloc[-1])
    prev_high = float(highest.iloc[-2]) if len(highest) >= 2 else float(highest.iloc[-1])
    cur_low   = float(lowest.iloc[-1])
    cur_atr   = float(atr_val.iloc[-1]) if not np.isnan(atr_val.iloc[-1]) else 0.0
    trend     = float(ema60.iloc[-1]) if not np.isnan(ema60.iloc[-1]) else cur_price
    env       = float(ema200.iloc[-1]) if not np.isnan(ema200.iloc[-1]) else cur_price

    env_tag = _market_env(cur_price, env)

    # 突破条件
    is_breakout    = cur_price >= prev_high
    is_bull_candle = float(close.iloc[-1]) >= float(open_col.iloc[-1])  # 阳线确认
    is_uptrend     = cur_price > trend

    # 追踪止损：找最近突破点的最高回撤8%
    trail_stop = None
    for i in range(len(df) - 1, max(len(df) - 60, 0), -1):
        if i < 1:
            break
        ph = float(highest.iloc[i - 1])
        cp = float(close.iloc[i])
        co = float(open_col.iloc[i])
        if cp >= ph and cp >= co:  # 突破 + 阳线
            # 找此后最高价
            max_price = cp
            for j in range(i, len(df)):
                mp = float(close.iloc[j])
                if mp > max_price:
                    max_price = mp
            trail_stop = max_price * 0.92  # 追踪止损8%
            break

    if is_breakout and is_bull_candle and is_uptrend and env_tag != "bear":
        signal = "BUY"
    elif trail_stop and cur_price < trail_stop:
        signal = "SELL"
    elif trail_stop and cur_price < cur_low:
        signal = "SELL"
    elif is_breakout:
        signal = "NEUTRAL"
    else:
        signal = "NEUTRAL"

    history = []
    for i in range(1, min(60, len(df))):
        idx = len(df) - i
        if idx < 1:
            break
        c  = float(close.iloc[idx])
        ph = float(highest.iloc[idx - 1]) if idx >= 1 else c
        co = float(open_col.iloc[idx])
        at = float(atr_val.iloc[idx]) if not np.isnan(atr_val.iloc[idx]) else 0.0
        if c >= ph and c >= co:  # 突破 + 阳线
            history.append({
                "date": str(df["date"].iloc[idx]),
                "signal": "BUY",
                "price": round(c, 2),
                "atr": round(at, 3)
            })

    conditions = {
        f"突破20日高({round(prev_high,2)})": "✅" if is_breakout else "❌",
        "阳线确认": "✅" if is_bull_candle else "❌",
        "价格>EMA60": "✅" if is_uptrend else "❌",
        "非熊市": "✅" if env_tag != "bear" else "❌",
    }

    result = {
        "signal": signal,
        "indicators": {
            "20日最高价": round(prev_high, 3),
            "10日最低价": round(cur_low, 3),
            "ATR(14)":   round(cur_atr, 3),
            "EMA60":     round(trend, 3),
            "EMA200":    round(env, 3),
            "追踪止损8%": round(trail_stop, 3) if trail_stop else None,
            "市场环境":   env_tag,
            "收盘价":     round(cur_price, 3),
        },
        "conditions": conditions,
        "signal_history": history[:10],
        "strategy_desc": f"ATR海龟v5（突破+阳线+EMA60+熊市空仓+追踪止损8%）",
    }
    _add_market_warnings(df, result)
    return result


# ============================================================
# 策略7b：回调入场策略信号 v7 + v11过滤
# ============================================================
def _signal_pullback(df: pd.DataFrame) -> dict:
    """v7: EMA20/60/200多头排列 + 回调到EMA20附近(±3%) + 收阳线"""
    close = df["close"]
    high  = df["high"]
    open_ = df["open"]
    ema20  = _ema(close, 20)
    ema60  = _ema(close, 60)
    ema200 = _ema(close, 200)
    atr    = _atr(df, 14)

    p = float(close.iloc[-1])
    o = float(open_.iloc[-1])
    e20 = float(ema20.iloc[-1])
    e60 = float(ema60.iloc[-1])
    e200 = float(ema200.iloc[-1])
    atr_v = float(atr.iloc[-1])

    # 多头排列
    is_aligned = e20 > e60 > e200

    # 市场环境
    if e200 <= 0:
        env_tag = "neutral"
    elif p > e200 * 1.10:
        env_tag = "bull"
    elif p < e200 * 0.90:
        env_tag = "bear"
    else:
        env_tag = "neutral"

    # 回调检测
    recent_high = float(high.iloc[-20:].max()) if len(high) >= 20 else p
    pullback_pct = (recent_high - p) / recent_high if recent_high > 0 else 0
    ema20_dist = abs(p - e20) / e20 if e20 > 0 else 1

    is_pullback = (0.03 <= pullback_pct <= 0.15 and ema20_dist <= 0.03)
    is_bull_candle = p >= o

    signal = "BUY" if (is_aligned and is_pullback and is_bull_candle and env_tag != "bear") else "HOLD"

    # 止损价格
    if atr_v > 0 and p > 0:
        atr_pct = atr_v / p
        if atr_pct > 0.04:
            dyn_mult = 2.0 * 0.7
        elif atr_pct > 0.025:
            dyn_mult = 2.0
        else:
            dyn_mult = 2.0 * 1.3
        stop_loss = p - dyn_mult * atr_v
    else:
        stop_loss = p * 0.92

    trail_stop = p * (1 - 0.08)  # 8%追踪止损

    result = {
        "signal": signal,
        "indicators": {
            "EMA20": round(e20, 3),
            "EMA60": round(e60, 3),
            "EMA200": round(e200, 3),
            "多头排列": is_aligned,
            "回调幅度": f"{pullback_pct*100:.1f}%",
            "EMA20距离": f"{ema20_dist*100:.1f}%",
            "收阳线": is_bull_candle,
            "止损价": round(stop_loss, 3),
            "追踪止损": round(trail_stop, 3),
            "市场环境": env_tag,
        },
        "signal_history": [],
    }
    _add_market_warnings(df, result)
    return result


# ============================================================
# 策略8：组合策略信号 v12（完全重构，与 strategies.py 对齐）
# ============================================================

# 组合策略常量（与 strategies.py CombinedStrategy.params 对齐）
_SIGNAL_WEIGHTS = {
    "dual_ma": 7, "macd": 4, "momentum": 10,
    "atr_turtle": 13, "pullback": 15,
    "rsi": 22, "bollinger": 28, "boll_rsi": 28,
}

_TREND_KEYS = ["dual_ma", "macd", "momentum", "atr_turtle", "pullback"]
_REVERSAL_KEYS = ["rsi", "bollinger", "boll_rsi"]


def _signal_combined(df: pd.DataFrame) -> dict:
    """
    v12: 组合策略信号 — 评分体系 + 事件驱动 + 多级过滤

    与 strategies.py CombinedStrategy._compute_score() + next() 完全对齐：
    1. 事件驱动评分：每个策略独立评分，同类取max
    2. 趋势确认加分：多头排列+15，连续N天在EMA20上方+5/+10
    3. 牛市动态权重：momentum/atr_turtle/pullback 加大权重
    4. 分级入场：score≥50(BUY)/≥40(BUY_CONSERVATIVE)/≥30(WEAK_BUY)
    5. 多级过滤：涨跌停/跳空/指数硬过滤/连跌反转保护
    6. v12: 仓位建议（90%/70%/50%）
    """
    close = df["close"]
    open_col = df["open"]
    price = float(close.iloc[-1])
    open_val = float(open_col.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else price

    # 计算所有需要的指标
    ema10 = _ema(close, 10)
    ema20 = _ema(close, 20)
    ema60 = _ema(close, 60)
    ema200 = _ema(close, 200)
    rsi = _rsi(close, 14)
    macd_line, signal_line, hist = _macd(close, 12, 26, 9)
    upper, mid, lower = _bollinger(close, 20, 2.0)
    adx = _adx(df, 14)
    atr_val = _atr(df, 14)
    vol_ma = df["volume"].rolling(20).mean()  # v14: 反转策略量能过滤

    # 当前指标值
    fast_val = float(ema10.iloc[-1]) if not np.isnan(ema10.iloc[-1]) else None
    slow_val = float(ema20.iloc[-1]) if not np.isnan(ema20.iloc[-1]) else None
    e20_val = float(ema20.iloc[-1]) if not np.isnan(ema20.iloc[-1]) else None
    e60_val = float(ema60.iloc[-1]) if not np.isnan(ema60.iloc[-1]) else None
    e200_val = float(ema200.iloc[-1]) if not np.isnan(ema200.iloc[-1]) else None
    rsi_val = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else 50
    rsi_prev = float(rsi.iloc[-2]) if len(rsi) >= 2 and not np.isnan(rsi.iloc[-2]) else rsi_val
    macd_cross = float(macd_line.iloc[-1]) - float(signal_line.iloc[-1]) if not np.isnan(macd_line.iloc[-1]) else 0
    macd_cross_prev = float(macd_line.iloc[-2]) - float(signal_line.iloc[-2]) if len(macd_line) >= 2 else 0
    macd_line_val = float(macd_line.iloc[-1]) if not np.isnan(macd_line.iloc[-1]) else 0
    adx_val = float(adx.iloc[-1]) if not np.isnan(adx.iloc[-1]) else 0
    roc = close.pct_change(15)
    roc_cur = float(roc.iloc[-1]) if not np.isnan(roc.iloc[-1]) else 0
    roc_prev = float(roc.iloc[-2]) if len(roc) >= 2 and not np.isnan(roc.iloc[-2]) else 0

    # 环境判断
    env_tag = _market_env(price, e200_val) if e200_val else "neutral"

    # 获取市场状态
    regime = calc_market_regime("cn")
    state = regime.get("state", "neutral")
    regime_weights = regime.get("weights", {})

    # v7: 牛市动态权重
    if state in ("strong_bull", "weak_bull"):
        dynamic_weights = dict(_SIGNAL_WEIGHTS)
        dynamic_weights["momentum"] = 20
        dynamic_weights["atr_turtle"] = 25
        dynamic_weights["pullback"] = 25
    else:
        dynamic_weights = dict(_SIGNAL_WEIGHTS)

    score = 0
    event_scores = {}
    triggered_events = []

    # ====== 趋势策略（事件驱动） ======

    # 1. 双均线：金叉 + ADX>20 + 非熊市
    dma_cross = float(fast_val - _ema(close, 30).iloc[-1]) if fast_val else 0
    dma_cross_prev = float(ema10.iloc[-2] - _ema(close, 30).iloc[-2]) if len(ema10) >= 2 else 0
    dma_triggered = (dma_cross > 0 and dma_cross_prev <= 0)
    if dma_triggered and adx_val > 20 and env_tag != "bear":
        event_scores["dual_ma"] = dynamic_weights["dual_ma"]
        triggered_events.append("dual_ma")

    # 2. MACD：金叉 + MACD>0 + 非熊市
    macd_triggered = (macd_cross > 0 and macd_cross_prev <= 0)
    if macd_triggered and macd_line_val > 0 and price > e60_val and env_tag != "bear":
        event_scores["macd"] = dynamic_weights["macd"]
        triggered_events.append("macd")

    # 3. 动量：v14 事件驱动 — ROC突破5%瞬间 + 涨幅<=50% + ATR%<=6%
    atr_pct_combined = float(atr_val.iloc[-1]) / price if price > 0 else 0
    mom_triggered = (roc_cur > 0.05 and roc_cur <= 0.50 and roc_prev <= 0.05
                     and atr_pct_combined <= 0.06
                     and price > e60_val and env_tag != "bear")
    if mom_triggered:
        event_scores["momentum"] = dynamic_weights["momentum"]
        triggered_events.append("momentum")

    # 4. 海龟：突破 + 阳线 + EMA60趋势 + 非熊市
    highest = df["high"].rolling(20).max()
    turtle_high = float(highest.iloc[-2]) if len(highest) >= 2 else float(highest.iloc[-1])
    turtle_triggered = (price >= turtle_high and price >= open_val
                        and price > e60_val and env_tag != "bear")
    if turtle_triggered:
        event_scores["atr_turtle"] = dynamic_weights["atr_turtle"]
        triggered_events.append("atr_turtle")

    # 4b. 回调入场
    pullback_triggered = False
    is_aligned = (e20_val and e60_val and e200_val and e20_val > e60_val > e200_val) or False
    if is_aligned:
        recent_high = float(df["high"].iloc[-20:].max()) if len(df) >= 20 else price
        pullback_pct = (recent_high - price) / recent_high if recent_high > 0 else 0
        ema20_dist = abs(price - e20_val) / e20_val if e20_val > 0 else 1
        if 0.03 <= pullback_pct <= 0.15 and ema20_dist <= 0.03 and price >= open_val:
            pullback_triggered = True
            event_scores["pullback"] = dynamic_weights.get("pullback", 15)
            triggered_events.append("pullback")

    # ====== 反转策略（事件驱动，有趋势信号时降权） ======
    has_trend_signal = len(triggered_events) > 0
    reversal_weight_factor = 0.5 if has_trend_signal else 1.0

    # v14: 反转策略公共过滤（ADX+量能）
    adx_for_filter = float(adx.iloc[-1]) if pd.notna(adx.iloc[-1]) else 0
    vol_for_filter = float(df["volume"].iloc[-1] / vol_ma.iloc[-1]) if pd.notna(vol_ma.iloc[-1]) and vol_ma.iloc[-1] > 0 else 0
    reversal_adx_ok = adx_for_filter >= 15
    reversal_vol_ok = vol_for_filter >= 0.80

    # 5. RSI：RSI<35 + RSI拐头 + 阳线确认 + 趋势过滤 + v14:ADX+量能
    rsi_triggered = (rsi_val < 35 and rsi_val > rsi_prev
                     and price >= open_val and price > e60_val * 0.92
                     and reversal_adx_ok and reversal_vol_ok)
    if rsi_triggered:
        event_scores["rsi"] = int(dynamic_weights["rsi"] * reversal_weight_factor)
        triggered_events.append("rsi")

    # 6. 布林带：触下轨 + RSI<40 + RSI拐头 + 阳线确认 + v14:ADX+量能
    bb_triggered = (price < float(lower.iloc[-1]) if not np.isnan(lower.iloc[-1]) else False
                    and rsi_val < 40 and rsi_val > rsi_prev and price >= open_val
                    and reversal_adx_ok and reversal_vol_ok)
    if bb_triggered:
        event_scores["bollinger"] = int(dynamic_weights["bollinger"] * reversal_weight_factor)
        triggered_events.append("bollinger")

    # 7. 布林+RSI：触下轨 + RSI<35 + RSI拐头 + 阳线确认 + v14:ADX+量能
    br_triggered = (price < float(lower.iloc[-1]) if not np.isnan(lower.iloc[-1]) else False
                    and rsi_val < 35 and rsi_val > rsi_prev and price >= open_val
                    and reversal_adx_ok and reversal_vol_ok)
    if br_triggered:
        event_scores["boll_rsi"] = int(dynamic_weights["boll_rsi"] * reversal_weight_factor)
        triggered_events.append("boll_rsi")

    # ====== 趋势确认加分 ======
    if is_aligned:
        score += 15  # 多头排列
        # v7: 趋势持续性加分
        days_above_ema20 = 0
        for i in range(1, min(6, len(df))):
            idx = len(df) - i
            if idx < 0:
                break
            if float(close.iloc[idx]) > float(ema20.iloc[idx]):
                days_above_ema20 += 1
            else:
                break
        if days_above_ema20 >= 5:
            score += 10
        elif days_above_ema20 >= 3:
            score += 5

    # v8: 同类策略取 max
    for category in (_TREND_KEYS, _REVERSAL_KEYS):
        active_in_cat = [e for e in triggered_events if e in category]
        if len(active_in_cat) > 1:
            best = max(active_in_cat, key=lambda e: event_scores.get(e, 0))
            for e in active_in_cat:
                if e != best:
                    triggered_events.remove(e)
                    del event_scores[e]

    # 累加事件分数
    score += sum(event_scores.values())

    # ====== 多级过滤 ======
    # v11: 涨跌停过滤
    high_val = float(df["high"].iloc[-1])
    low_val = float(df["low"].iloc[-1])
    limit_up = _is_limit_up(price, high_val)
    limit_down = _is_limit_down(price, low_val)
    gap_risk = _overnight_gap_risk(open_val, prev_close) > 0.03

    filtered = False
    filter_reasons = []
    if limit_up:
        filtered = True
        filter_reasons.append("涨停中，信号仅供参考")
    if limit_down:
        filtered = True
        filter_reasons.append("当前跌停，不建议买入")
    if gap_risk:
        filtered = True
        filter_reasons.append(f"隔夜跳空风险")

    # 分类事件
    reversal_events = [e for e in triggered_events if e in _REVERSAL_KEYS]
    trend_events = [e for e in triggered_events if e in _TREND_KEYS]

    # v6.2b: 反转策略在连续下跌趋势中禁用
    declining_reversal_filtered = False
    if reversal_events and not trend_events:
        is_declining = (e60_val and price < e60_val
                        and float(close.iloc[-2]) < float(open_col.iloc[-2])
                        and (len(df) >= 3 and float(close.iloc[-3]) < float(open_col.iloc[-3])))
        if is_declining:
            triggered_events = trend_events
            declining_reversal_filtered = True
            filter_reasons.append("连续下跌趋势中，反转信号被禁用")

    # v13: 动态反转门槛（替代固定≥2个硬性要求）
    # 震荡市(ADX<20)：1个反转信号+价格>EMA60趋势确认即可
    # 趋势市(ADX≥20)：仍需≥2个反转信号
    reversal_resonance_filtered = False
    remaining_reversal = [e for e in triggered_events if e in _REVERSAL_KEYS]
    if remaining_reversal and not trend_events and len(remaining_reversal) < 2:
        # 检查ADX是否<20（震荡市）且价格>EMA60（趋势确认）
        adx_val = float(adx.iloc[-1]) if pd.notna(adx.iloc[-1]) else 25
        ema60_val = float(ema60.iloc[-1]) if pd.notna(ema60.iloc[-1]) else 0
        if adx_val >= 20 or close.iloc[-1] <= ema60_val:
            triggered_events = []
            reversal_resonance_filtered = True
            filter_reasons.append("趋势市中单反转信号不可靠")

    # v11: 指数硬过滤
    index_filtered = False
    remaining_trend = [e for e in triggered_events if e in _TREND_KEYS]
    remaining_reversal = [e for e in triggered_events if e in _REVERSAL_KEYS]
    if state == "strong_bear" and remaining_trend and not remaining_reversal:
        triggered_events = []
        index_filtered = True
        filter_reasons.append("强熊市禁止纯趋势入场")
    elif state == "weak_bear" and remaining_trend and not remaining_reversal and score < 45:
        triggered_events = []
        index_filtered = True
        filter_reasons.append(f"弱熊市趋势信号分数不足45(当前:{score})")

    # EMA200下方禁止纯趋势
    if e200_val and price < e200_val and remaining_trend and not remaining_reversal:
        triggered_events = []
        filter_reasons.append("EMA200下方禁止纯趋势入场")

    # ====== 信号判定 ======
    has_trend_event = any(e in _TREND_KEYS for e in triggered_events)
    has_reversal_only = all(e in _REVERSAL_KEYS for e in triggered_events)

    if has_trend_event:
        min_score = 30
    else:
        min_score = 40

    if filtered:
        signal = "FILTERED"
        target_pct = 0
    elif not triggered_events:
        signal = "NEUTRAL"
        target_pct = 0
    elif score >= 50:
        signal = "BUY"
        target_pct = 0.90
    elif score >= 40:
        signal = "BUY_CONSERVATIVE"
        target_pct = 0.70
    elif score >= min_score and price > e60_val:
        signal = "WEAK_BUY"
        target_pct = 0.50
    else:
        signal = "NEUTRAL"
        target_pct = 0

    # 生成子策略信号详情
    sub_signals = {}
    sub_details = {}
    sub_funcs = {
        "dual_ma": _signal_dual_ma,
        "macd": _signal_macd,
        "momentum": _signal_momentum,
        "atr_turtle": _signal_atr_turtle,
        "pullback": _signal_pullback,
        "rsi": _signal_rsi,
        "bollinger": _signal_bollinger,
        "boll_rsi": _signal_boll_rsi,
    }
    for key, func in sub_funcs.items():
        try:
            result = func(df)
            sub_signals[key] = result.get("signal", "NEUTRAL")
            sub_details[key] = {
                "signal": sub_signals[key],
                "indicators": result.get("indicators", {}),
            }
        except Exception as e:
            sub_signals[key] = "ERROR"
            sub_details[key] = {"signal": "ERROR", "error": str(e)}

    # 构建条件检查
    conditions = {
        "触发事件": ", ".join(triggered_events) if triggered_events else "无",
        "事件分数": {k: v for k, v in event_scores.items()},
        "总评分": score,
        "入场门槛": min_score,
        "多头排列": "✅" if is_aligned else "❌",
        "涨跌停过滤": "⚠️ " + "; ".join(filter_reasons) if filter_reasons else "✅ 通过",
    }

    result = {
        "signal": signal,
        "market_regime": regime,
        "sub_signals": sub_signals,
        "triggered_events": triggered_events,
        "event_scores": event_scores,
        "score": score,
        "target_pct": target_pct,
        "buy_count": sum(1 for s in sub_signals.values() if s == "BUY"),
        "sell_count": sum(1 for s in sub_signals.values() if s in ("SELL", "HOLD_CASH")),
        "strategy_weights": dynamic_weights,
        "details": sub_details,
        "indicators": {
            "市场状态": regime.get("state_cn", "未知"),
            "综合评分": score,
            "建议仓位": f"{target_pct*100:.0f}%" if target_pct > 0 else "不建议入场",
            "收盘价": round(price, 3),
        },
        "conditions": conditions,
        "signal_history": [],
        "strategy_desc": (
            f"组合策略v12（{regime.get('state_cn', '未知')} "
            f"评分:{score}/100 事件:{','.join(triggered_events) if triggered_events else '无'} "
            f"仓位:{target_pct*100:.0f}%)"
        ),
    }
    if filter_reasons:
        result["signal_warning"] = "; ".join(filter_reasons)
    return result


# ============================================================
# 市场状态查询（v6 新增）
# ============================================================
def calc_market_regime(market: str = "cn") -> dict:
    """
    查询当前市场状态（从预计算 CSV 加载）
    
    参数:
        market: 市场 "cn"|"hk"|"us"
    返回:
        dict: {date, score, state, state_cn, weights, indicators}
    """
    try:
        from market_regime import MarketRegimeDetector, REGIME_CSV, STATE_NAMES
        
        csv_path = str(REGIME_CSV)
        if market != "cn":
            # 港股/美股暂用 A 股市场状态（可后续扩展）
            csv_path = str(REGIME_CSV)
        
        detector = MarketRegimeDetector.from_csv(csv_path)
        return detector.get_latest()
    except Exception as e:
        logger.warning(f"获取市场状态失败: {e}")
        return {
            "date": date.today().isoformat(),
            "score": 50.0,
            "state": "neutral",
            "state_cn": "中性",
            "weights": {
                "dual_ma": 0.07, "macd": 0.04, "momentum": 0.04,
                "atr_turtle": 0.04, "pullback": 0.03,
                "rsi": 0.22, "bollinger": 0.28, "boll_rsi": 0.28,
            },
            "indicators": {
                "ema200_score": 50.0, "macd_score": 50.0,
                "adx_score": 50.0, "pe_score": 50.0, "north_score": 50.0,
            },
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
    "pullback":   _signal_pullback,     # v7 新增
    "combined":   _signal_combined,     # v12 重构
}


def calc_signal(symbol: str, market: str, strategy: str) -> dict:
    """
    拉取最近 180 天数据，计算策略的当前信号。
    返回 dict，包含 signal / indicators / signal_history / last_price / update_time
    """
    end_date   = date.today().isoformat()
    start_date = (date.today() - timedelta(days=180)).isoformat()

    # 标准化市场参数（shsz/gem/star → cn/hk/us）
    market = normalize_market(market)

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
        # v6: 为所有策略附加市场状态信息
        if strategy != "combined":
            regime = calc_market_regime(market)
            result["market_regime"] = regime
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
