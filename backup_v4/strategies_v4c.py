"""
策略模块 — v4c 方案C优化版
基于 v3 vs v4b 10年回测对比分析，采用分策略差异化优化方案

v4c 优化逻辑：
  - 反转策略（RSI、布林、布林+RSI）：不做 EMA200 环境限制，保留 ATR 动态止损 + ST过滤
  - 趋势策略（双均线、MACD、动量、海龟）：保留 EMA200 熊市空仓 + ATR 动态止损
  - 所有策略：固定 90% 仓位（取消动态仓位，恢复高盈亏比）
  - ATR 动态止损修正方向：高波动率收紧（×0.7），低波动率放宽（×1.3）
  - ST/次新/低流动性过滤：在 batch_analyze.py 的股票池筛选层实现
"""
import backtrader as bt
import pandas as pd


# ============================================================
# 通用工具函数
# ============================================================

def _market_env(price, ema200):
    """
    根据 EMA200 判断市场环境（仅趋势策略使用）。
    返回: ("bull"|"neutral"|"bear", env_score)
    阈值 ±10%：价格在 EMA200 上下 10% 内视为中性
    """
    if price > ema200 * 1.10:
        return "bull", 1.0
    elif price < ema200 * 0.90:
        return "bear", 0.4
    else:
        return "neutral", 0.7


def _dynamic_atr_stop(base_mult, atr_pct):
    """
    v4c 修正：ATR 动态止损倍数。
    v4b 的问题：高波动率放大止损（×1.5）→ 止损更远 → 亏损更多
    v4c 修正：高波动率收紧止损（×0.7）→ 止损更近 → 保护本金
              低波动率放宽止损（×1.3）→ 止损更远 → 避免被正常波动震出
    """
    if atr_pct > 0.04:       # 高波动率（日均振幅>4%）
        return base_mult * 0.7
    elif atr_pct > 0.025:    # 中波动率
        return base_mult * 1.0
    else:                    # 低波动率（日均振幅<2.5%）
        return base_mult * 1.3


def _dynamic_atr_stop_reversal(base_mult, atr_pct):
    """
    反转策略专用 ATR 止损。
    反转策略在高波动率时入场（超卖反弹），需要更宽松的止损（给反弹留空间）。
    低波动率时收紧止损（反转信号较弱）。
    """
    if atr_pct > 0.04:       # 高波动率 → 放宽止损（反弹需要更多空间）
        return base_mult * 1.3
    elif atr_pct > 0.025:    # 中波动率
        return base_mult * 1.0
    else:                    # 低波动率 → 收紧止损（反转信号弱，快进快出）
        return base_mult * 0.8


# ============================================================
# 策略1：双均线策略 v4c（趋势策略：熊市空仓 + ATR动态止损 + 固定仓位）
# ============================================================
class DualMAStrategy(bt.Strategy):
    """
    双均线金叉死叉策略 v4c
    改进：EMA200 熊市空仓 + ATR 动态止损 + 固定 90% 仓位
    """
    params = (
        ("fast_period",     10),
        ("slow_period",     30),
        ("adx_period",      14),
        ("adx_threshold",   15),
        ("env_period",     200),
        ("atr_period",      14),
        ("atr_stop",       2.0),
        ("max_hold_days",   30),
        ("printlog",      False),
    )

    def __init__(self):
        self.fast_ma   = bt.indicators.EMA(self.data.close, period=self.p.fast_period)
        self.slow_ma   = bt.indicators.EMA(self.data.close, period=self.p.slow_period)
        self.crossover = bt.indicators.CrossOver(self.fast_ma, self.slow_ma)
        self.adx       = bt.indicators.AverageDirectionalMovementIndex(
            self.data, period=self.p.adx_period
        )
        self.env_ma    = bt.indicators.EMA(self.data.close, period=self.p.env_period)
        self.atr       = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None

    def next(self):
        price    = self.data.close[0]
        atr_val  = self.atr[0] or 0.0001
        atr_pct  = atr_val / price if price > 0 else 0
        env      = self.env_ma[0]
        env_tag, _ = _market_env(price, env)

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # 金叉 + ADX>15 + 价格>慢线 + 非熊市
            if (self.crossover > 0
                    and self.adx[0] > self.p.adx_threshold
                    and price > self.slow_ma[0]
                    and env_tag != "bear"):
                self.order_target_percent(target=0.90)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 价格:{price:.2f} 环境:{env_tag}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4c: 修正 ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            stop = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * 0.95
            stop_line = max(stop, trail_stop)

            # 熊市保护：立即清仓
            if env_tag == "bear":
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
            elif self.crossover < 0 or price < stop_line or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略2：RSI 超买超卖策略 v4c（反转策略：无EMA200限制 + ATR动态止损 + 固定仓位）
# ============================================================
class RSIStrategy(bt.Strategy):
    """
    RSI 超买超卖反转策略 v4c
    v4c 改进：移除 EMA200 环境限制（反转策略在弱势中更有效）
             只加 ATR 动态止损 + 固定 90% 仓位
    """
    params = (
        ("rsi_period",   14),
        ("oversold",     35),
        ("overbought",   65),
        ("trend_period", 60),
        ("atr_period",   14),
        ("atr_stop",    2.0),
        ("trail_pct",   0.05),
        ("max_hold_days", 30),
        ("printlog",   False),
    )

    def __init__(self):
        self.rsi      = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.trend_ma = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.atr      = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # RSI 超卖 + 价格在趋势线88%以上（不做 EMA200 限制）
            if self.rsi[0] < self.p.oversold and price > trend * 0.88:
                self.order_target_percent(target=0.90)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} RSI:{self.rsi[0]:.1f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4c: 反转策略 ATR 动态止损（高波动放宽、低波动收紧）
            dyn_mult = _dynamic_atr_stop_reversal(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if self.rsi[0] > self.p.overbought or price < stop_line or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略3：MACD 策略 v4c（趋势策略：熊市空仓 + ATR动态止损 + 固定仓位）
# ============================================================
class MACDStrategy(bt.Strategy):
    """
    MACD 金叉死叉策略 v4c
    改进：EMA200 熊市空仓 + ATR 动态止损 + 固定 90% 仓位
    """
    params = (
        ("fast",          12),
        ("slow",          26),
        ("signal",         9),
        ("trend_period",  60),
        ("env_period",   200),
        ("atr_period",    14),
        ("atr_stop",     1.5),
        ("max_hold_days", 30),
        ("printlog",    False),
    )

    def __init__(self):
        macd = bt.indicators.MACD(
            self.data.close,
            period_me1=self.p.fast,
            period_me2=self.p.slow,
            period_signal=self.p.signal,
        )
        self.macd_line   = macd.macd
        self.signal_line = macd.signal
        self.crossover   = bt.indicators.CrossOver(self.macd_line, self.signal_line)
        self.trend_ma    = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.env_ma      = bt.indicators.EMA(self.data.close, period=self.p.env_period)
        self.atr         = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days   = 0
        self.highest_held = None

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]
        env   = self.env_ma[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        env_tag, _ = _market_env(price, env)

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # MACD 金叉 + MACD>0 + 价格>趋势 + 非熊市
            if (self.crossover > 0
                    and self.macd_line[0] > 0
                    and price > trend
                    and env_tag != "bear"):
                self.order_target_percent(target=0.90)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} MACD:{self.macd_line[0]:.2f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4c: 修正 ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * 0.95
            stop_line  = max(atr_stop, trail_stop)

            # 熊市保护
            if env_tag == "bear":
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
            elif (self.crossover < 0 or price < trend * 0.97
                    or price < stop_line or self.hold_days > self.p.max_hold_days):
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略4：布林带策略 v4c（反转策略：无EMA200限制 + ATR动态止损 + 固定仓位）
# ============================================================
class BollingerStrategy(bt.Strategy):
    """
    布林带突破策略 v4c
    v4c 改进：移除 EMA200 环境限制（布林带是反转策略）
             只加 ATR 动态止损 + 固定 90% 仓位
    """
    params = (
        ("period",         20),
        ("devfactor",     2.0),
        ("rsi_period",     14),
        ("rsi_threshold",  40),
        ("atr_period",     14),
        ("atr_stop_mult", 1.5),
        ("trail_pct",    0.05),
        ("max_hold_days",  30),
        ("printlog",    False),
    )

    def __init__(self):
        self.boll = bt.indicators.BollingerBands(
            self.data.close, period=self.p.period, devfactor=self.p.devfactor
        )
        self.rsi      = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.atr      = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None

    def next(self):
        price = self.data.close[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            rsi_oversold  = self.rsi[0] < self.p.rsi_threshold
            rsi_turning   = self.rsi[0] > self.rsi[-1]
            # 不做 EMA200 限制（反转策略在弱势中更有效）
            if price < self.boll.lines.bot[0] and rsi_oversold and rsi_turning:
                self.order_target_percent(target=0.90)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} p:{price:.2f} RSI:{self.rsi[0]:.1f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4c: 反转策略 ATR 动态止损
            dyn_mult = _dynamic_atr_stop_reversal(self.p.atr_stop_mult, atr_pct)
            stop = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line = max(stop, trail_stop)

            if price > self.boll.lines.top[0] or price < stop_line or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略5：动量策略 v4c（趋势策略：熊市空仓 + ATR动态止损 + 固定仓位）
# ============================================================
class MomentumStrategy(bt.Strategy):
    """
    动量策略 v4c
    改进：EMA200 熊市空仓 + ATR 动态止损 + 固定 90% 仓位
    """
    params = (
        ("period",          15),
        ("threshold",      0.05),
        ("trend_period",    60),
        ("env_period",     200),
        ("min_hold_days",    5),
        ("atr_period",      14),
        ("atr_stop",       1.5),
        ("trail_pct",      0.05),
        ("max_hold_days",   30),
        ("printlog",      False),
    )

    def __init__(self):
        self.momentum  = bt.indicators.ROC(self.data.close, period=self.p.period)
        self.trend_ma  = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.env_ma    = bt.indicators.EMA(self.data.close, period=self.p.env_period)
        self.atr       = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.hold_days = 0
        self.entry_price = None
        self.highest_held = None

    def next(self):
        mom   = self.momentum[0]
        price = self.data.close[0]
        trend = self.trend_ma[0]
        env   = self.env_ma[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        env_tag, _ = _market_env(price, env)

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # 动量 > 5% + 价格>趋势 + 非熊市
            if (mom > self.p.threshold
                    and price > trend
                    and env_tag != "bear"):
                self.order_target_percent(target=0.90)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 动量:{mom*100:.2f}%")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4c: 修正 ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            # 熊市保护
            if env_tag == "bear":
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
            elif (self.hold_days >= self.p.min_hold_days
                    and (mom < 0 or price < stop_line or self.hold_days > self.p.max_hold_days)):
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略6：布林带 + RSI 组合策略 v4c（反转策略：无EMA200限制 + ATR动态止损 + 固定仓位）
# ============================================================
class BollingerRSIStrategy(bt.Strategy):
    """
    布林带 + RSI 双重确认策略 v4c
    v4c 改进：移除 EMA200 环境限制（组合是反转策略）
             只加 ATR 动态止损 + 固定 90% 仓位
    """
    params = (
        ("bb_period",    20),
        ("bb_dev",      2.0),
        ("rsi_period",   14),
        ("rsi_buy",      35),
        ("rsi_sell",     65),
        ("atr_period",   14),
        ("atr_stop",    1.5),
        ("trail_pct",   0.05),
        ("max_hold_days", 30),
        ("printlog",  False),
    )

    def __init__(self):
        self.boll = bt.indicators.BollingerBands(
            self.data.close, period=self.p.bb_period, devfactor=self.p.bb_dev
        )
        self.rsi  = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.atr  = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None

    def next(self):
        price = self.data.close[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # 不做 EMA200 限制（反转策略）
            if price < self.boll.lines.bot[0] and self.rsi[0] < self.p.rsi_buy:
                self.order_target_percent(target=0.90)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} price:{price:.2f} RSI:{self.rsi[0]:.1f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4c: 反转策略 ATR 动态止损
            dyn_mult = _dynamic_atr_stop_reversal(self.p.atr_stop, atr_pct)
            stop = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line = max(stop, trail_stop)

            if (price > self.boll.lines.top[0] or self.rsi[0] > self.p.rsi_sell
                    or price < stop_line or self.hold_days > self.p.max_hold_days):
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略7：ATR 海龟策略 v4c（趋势策略：熊市空仓 + ATR动态止损 + 固定仓位）
# ============================================================
class ATRTurtleStrategy(bt.Strategy):
    """
    海龟式 ATR 趋势跟踪策略 v4c
    改进：EMA200 熊市空仓 + ATR 动态止损 + 固定 90% 仓位
    """
    params = (
        ("entry_period",  20),
        ("exit_period",   10),
        ("atr_period",    14),
        ("atr_mult",     2.0),
        ("trend_period",  60),
        ("env_period",   200),
        ("trail_pct",    0.06),
        ("max_hold_days", 30),
        ("printlog",   False),
    )

    def __init__(self):
        self.highest   = bt.indicators.Highest(self.data.high, period=self.p.entry_period)
        self.lowest    = bt.indicators.Lowest(self.data.low,   period=self.p.exit_period)
        self.atr       = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.trend_ma  = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.env_ma    = bt.indicators.EMA(self.data.close, period=self.p.env_period)
        self.entry_price  = None
        self.highest_held = None
        self.hold_days    = 0

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]
        env   = self.env_ma[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        env_tag, _ = _market_env(price, env)

        if not self.position:
            self.highest_held = None
            self.hold_days = 0
            is_breakout    = price >= self.highest[-1]
            is_bull_candle = self.data.close[0] >= self.data.open[0]
            is_uptrend     = price > trend
            # 突破 + 阳线 + 上升趋势 + 非熊市
            if is_breakout and is_bull_candle and is_uptrend and env_tag != "bear":
                self.order_target_percent(target=0.90)
                self.entry_price  = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 突破:{price:.2f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4c: 修正 ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_mult, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            # 熊市保护
            if env_tag == "bear":
                self.order_target_percent(target=0.0)
                self.entry_price  = None
                self.highest_held = None
            elif price < stop_line or price < self.lowest[-1] or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price  = None
                self.highest_held = None


# ============================================================
# 策略注册表
# ============================================================
STRATEGIES = {
    "dual_ma":    {
        "class":  DualMAStrategy,
        "name":   "双均线策略",
        "params": {"fast_period": 10, "slow_period": 30,
                   "adx_period": 14, "adx_threshold": 15,
                   "env_period": 200, "atr_period": 14, "atr_stop": 2.0,
                   "max_hold_days": 30},
    },
    "rsi":        {
        "class":  RSIStrategy,
        "name":   "RSI超买超卖",
        "params": {"rsi_period": 14, "oversold": 35, "overbought": 65,
                   "trend_period": 60,
                   "atr_period": 14, "atr_stop": 2.0, "trail_pct": 0.05,
                   "max_hold_days": 30},
    },
    "macd":       {
        "class":  MACDStrategy,
        "name":   "MACD策略",
        "params": {"fast": 12, "slow": 26, "signal": 9, "trend_period": 60,
                   "env_period": 200, "atr_period": 14, "atr_stop": 1.5,
                   "max_hold_days": 30},
    },
    "bollinger":  {
        "class":  BollingerStrategy,
        "name":   "布林带策略",
        "params": {"period": 20, "devfactor": 2.0, "rsi_period": 14,
                   "rsi_threshold": 40,
                   "atr_period": 14, "atr_stop_mult": 1.5, "trail_pct": 0.05,
                   "max_hold_days": 30},
    },
    "momentum":   {
        "class":  MomentumStrategy,
        "name":   "动量策略",
        "params": {"period": 15, "threshold": 0.05, "trend_period": 60,
                   "env_period": 200, "min_hold_days": 5,
                   "atr_period": 14, "atr_stop": 1.5, "trail_pct": 0.05,
                   "max_hold_days": 30},
    },
    "boll_rsi":   {
        "class":  BollingerRSIStrategy,
        "name":   "布林带+RSI组合",
        "params": {"bb_period": 20, "bb_dev": 2.0, "rsi_period": 14,
                   "rsi_buy": 35, "rsi_sell": 65,
                   "atr_period": 14, "atr_stop": 1.5, "trail_pct": 0.05,
                   "max_hold_days": 30},
    },
    "atr_turtle": {
        "class":  ATRTurtleStrategy,
        "name":   "ATR海龟策略",
        "params": {"entry_period": 20, "exit_period": 10, "atr_period": 14,
                   "atr_mult": 2.0, "trend_period": 60, "env_period": 200,
                   "trail_pct": 0.06, "max_hold_days": 30},
    },
}
