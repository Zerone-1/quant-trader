"""
策略模块 — v4 全面优化版
基于 5,366 只沪深主板 10 年回测（2016-2025）数据进行系统性优化

v4 优化清单：
  1. ST/次新/低流动性过滤：在 batch_analyze.py 的股票池筛选层实现
  2. ATR 动态止损：全策略根据波动率调整止损倍数（高波动率收紧、低波动率放宽）
  3. 市场环境识别（EMA200）：升级 EMA120→EMA200，引入三级环境（牛/震荡/熊）
  4. 动态仓位管理：根据信号强度和市场环境动态调整仓位（30%~95%）
  5. 参数自适应：按 ATR 百分比分组，高/低波动率使用不同参数
"""
import backtrader as bt
import pandas as pd


# ============================================================
# 通用工具函数
# ============================================================

def _volatility_regime(atr_pct):
    """
    根据 ATR% 判断波动率区间，返回波动率调节系数。
    ATR% = ATR / close，反映日波动幅度占价格的百分比。
    """
    if atr_pct > 0.04:      # 高波动率（日均振幅>4%）
        return "high", 1.3    # 止损放大系数，止损更紧（倍数×1.3效果更紧）
    elif atr_pct > 0.02:     # 中波动率
        return "mid", 1.0
    else:                    # 低波动率（日均振幅<2%）
        return "low", 0.7     # 止损放大系数，止损更松（倍数×0.7效果更松）


def _market_env(price, ema200):
    """
    根据 EMA200 判断市场环境。
    返回: ("bull"|"neutral"|"bear", env_score)
    env_score: 1.0（牛市）/ 0.7（中性）/ 0.4（熊市）
    
    v4b: 放宽阈值，±10% 范围内算中性（原 ±5% 太严格导致零交易率暴增）
    """
    if price > ema200 * 1.10:
        return "bull", 1.0
    elif price < ema200 * 0.90:
        return "bear", 0.4
    else:
        return "neutral", 0.7


def _calc_target_pct(env_score, signal_strength):
    """
    动态仓位计算。
    signal_strength: 0.0~1.0，信号强度（指标偏离阈值的程度）
    env_score: 0.4~1.0，市场环境得分
    v4b: 提高最低仓位到 50%，避免因仓位过低导致零交易
    """
    base = 0.50   # 最低仓位 50%（v4b: 从 30% 提高）
    scale = 0.45  # 最多再加 45%
    return min(base + scale * env_score * signal_strength, 0.95)


def _dynamic_atr_stop(base_mult, atr_pct):
    """
    ATR 动态止损倍数。
    高波动率时放大倍数（止损更远，避免被震出）
    低波动率时缩小倍数（止损更近，保护利润）
    """
    if atr_pct > 0.04:
        return base_mult * 1.5
    elif atr_pct > 0.025:
        return base_mult * 1.0
    else:
        return base_mult * 0.7


# ============================================================
# 策略1：双均线策略 v4（环境识别 + 动态仓位 + ATR动态止损）
# ============================================================
class DualMAStrategy(bt.Strategy):
    """
    双均线金叉死叉策略 v4
    改进：EMA200 环境识别 + 动态仓位 + ATR 动态止损
    """
    params = (
        ("fast_period",     10),
        ("slow_period",     30),
        ("adx_period",      14),
        ("adx_threshold",   15),
        ("env_period",     200),   # v4: EMA120→EMA200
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
        self._trade_count = 0   # v4: 跟踪交易次数

    def next(self):
        price    = self.data.close[0]
        atr_val  = self.atr[0] or 0.0001
        atr_pct  = atr_val / price if price > 0 else 0
        env      = self.env_ma[0]
        env_tag, env_score = _market_env(price, env)

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # 金叉 + ADX>15 + 价格>慢线
            if self.crossover > 0 and self.adx[0] > self.p.adx_threshold and price > self.slow_ma[0]:
                # v4: 动态仓位
                sig_strength = min(self.adx[0] / 40.0, 1.0)  # ADX 越高信号越强
                target = _calc_target_pct(env_score, sig_strength)
                self.order_target_percent(target=target)
                self.entry_price = price
                self.highest_held = price
                self._trade_count += 1
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 价格:{price:.2f} 仓位:{target:.0%} 环境:{env_tag}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4: ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            stop = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * 0.95
            stop_line = max(stop, trail_stop)

            # v4: 熊市加仓保护（价格跌破 EMA200 时减仓到 30%）
            if env_tag == "bear" and self.position:
                self.order_target_percent(target=0.0)
                if self.p.printlog:
                    print(f"[熊市保护卖出] {self.data.datetime.date()} 价格:{price:.2f}")
                self.entry_price = None
                self.highest_held = None
            elif self.crossover < 0 or price < stop_line or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    reason = "死叉" if self.crossover < 0 else ("时间止损" if self.hold_days > self.p.max_hold_days else "止损")
                    print(f"[{reason}卖出] {self.data.datetime.date()} 价格:{price:.2f} stop:{stop_line:.2f}")


# ============================================================
# 策略2：RSI 超买超卖策略 v4（动态止损 + 动态仓位 + 环境识别）
# ============================================================
class RSIStrategy(bt.Strategy):
    """
    RSI 超买超卖反转策略 v4
    改进：ATR 动态止损 + 动态仓位 + EMA200 环境识别
    注意：RSI 反转策略在弱势环境中反而更有效（超卖反弹），
          所以只在"熊市极弱"（价格 < EMA200*90%）时才限制开仓
    """
    params = (
        ("rsi_period",   14),
        ("oversold",     35),
        ("overbought",   65),
        ("trend_period", 60),
        ("env_period",   200),   # v4: EMA200
        ("atr_period",   14),
        ("atr_stop",    2.0),
        ("trail_pct",   0.05),
        ("max_hold_days", 30),
        ("printlog",   False),
    )

    def __init__(self):
        self.rsi      = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.trend_ma = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.env_ma   = bt.indicators.EMA(self.data.close, period=self.p.env_period)
        self.atr      = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        env = self.env_ma[0]
        env_tag, env_score = _market_env(price, env)

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # RSI 超卖 + 价格在趋势线88%以上
            # v4: 熊市极弱时（< EMA200*90%）限制开仓
            if (self.rsi[0] < self.p.oversold
                    and price > trend * 0.88
                    and not (env_tag == "bear" and price < env * 0.90)):
                # v4: RSI 越低信号越强
                sig_strength = min((self.p.oversold - self.rsi[0]) / 20.0, 1.0)
                # RSI 策略在弱势中反而有效，env_score 不做硬限制
                adjusted_env = max(env_score, 0.5)
                target = _calc_target_pct(adjusted_env, sig_strength)
                self.order_target_percent(target=target)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} RSI:{self.rsi[0]:.1f} 仓位:{target:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4: ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if self.rsi[0] > self.p.overbought or price < stop_line or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} RSI:{self.rsi[0]:.1f} 价格:{price:.2f}")


# ============================================================
# 策略3：MACD 策略 v4（环境识别 + 动态仓位 + 动态止损）
# ============================================================
class MACDStrategy(bt.Strategy):
    """
    MACD 金叉死叉策略 v4
    改进：EMA200 环境识别（更严格，只在牛/中性环境开仓）+ 动态仓位 + ATR 动态止损
    """
    params = (
        ("fast",          12),
        ("slow",          26),
        ("signal",         9),
        ("trend_period",  60),
        ("env_period",   200),     # v4: EMA200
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
        env_tag, env_score = _market_env(price, env)

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # v4: MACD 是趋势策略，熊市不开仓
            if (self.crossover > 0
                    and self.macd_line[0] > 0
                    and price > trend
                    and env_tag != "bear"):
                sig_strength = min(abs(self.macd_line[0]) / 1.0, 1.0)
                target = _calc_target_pct(env_score, sig_strength)
                self.order_target_percent(target=target)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} MACD:{self.macd_line[0]:.2f} 仓位:{target:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4: ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * 0.95
            stop_line  = max(atr_stop, trail_stop)

            if (self.crossover < 0 or price < trend * 0.97
                    or price < stop_line or self.hold_days > self.p.max_hold_days):
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} price:{price:.2f}")


# ============================================================
# 策略4：布林带策略 v4（动态止损 + 动态仓位 + 环境识别）
# ============================================================
class BollingerStrategy(bt.Strategy):
    """
    布林带突破策略 v4
    改进：ATR 动态止损 + 动态仓位 + EMA200 环境识别
    反转策略，保留在弱势环境中的入场能力（但熊市极弱时限制）
    """
    params = (
        ("period",         20),
        ("devfactor",     2.0),
        ("rsi_period",     14),
        ("rsi_threshold",  40),
        ("env_period",    200),   # v4: EMA200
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
        self.env_ma   = bt.indicators.EMA(self.data.close, period=self.p.env_period)
        self.atr      = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None

    def next(self):
        price = self.data.close[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        env = self.env_ma[0]
        env_tag, env_score = _market_env(price, env)

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            rsi_oversold  = self.rsi[0] < self.p.rsi_threshold
            rsi_turning   = self.rsi[0] > self.rsi[-1]
            # v4: 熊市极弱时限制
            if (price < self.boll.lines.bot[0] and rsi_oversold and rsi_turning
                    and not (env_tag == "bear" and price < env * 0.90)):
                sig_strength = min((self.p.rsi_threshold - self.rsi[0]) / 15.0, 1.0)
                adjusted_env = max(env_score, 0.5)
                target = _calc_target_pct(adjusted_env, sig_strength)
                self.order_target_percent(target=target)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} p:{price:.2f} RSI:{self.rsi[0]:.1f} 仓位:{target:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4: ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop_mult, atr_pct)
            stop = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line = max(stop, trail_stop)

            if price > self.boll.lines.top[0] or price < stop_line or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} price:{price:.2f}")


# ============================================================
# 策略5：动量策略 v4（严格环境过滤 + 动态仓位 + ATR动态止损）
# ============================================================
class MomentumStrategy(bt.Strategy):
    """
    动量策略 v4
    改进：EMA200 环境识别（仅牛市允许）+ 动态仓位 + ATR 动态止损
    动量策略是强趋势跟随策略，严格限制只在牛市环境中运行
    """
    params = (
        ("period",          15),
        ("threshold",      0.05),
        ("trend_period",    60),
        ("env_period",     200),    # v4: EMA200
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
        env_tag, env_score = _market_env(price, env)

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # v4: 动量策略在牛/中性环境允许，熊市禁止
            if (mom > self.p.threshold
                    and price > trend
                    and env_tag != "bear"):
                sig_strength = min(mom / 0.10, 1.0)  # 动量越强信号越强
                target = _calc_target_pct(env_score, sig_strength)
                self.order_target_percent(target=target)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 动量:{mom*100:.2f}% 仓位:{target:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4: ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            # v4: 环境转为熊市时立即止损出场
            if env_tag == "bear":
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[熊市止损] {self.data.datetime.date()} 价格:{price:.2f}")
            elif (self.hold_days >= self.p.min_hold_days
                    and (mom < 0 or price < stop_line or self.hold_days > self.p.max_hold_days)):
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} 动量:{mom*100:.2f}% 持仓:{self.hold_days}天")


# ============================================================
# 策略6：布林带 + RSI 组合策略 v4（动态止损 + 动态仓位 + 环境识别）
# ============================================================
class BollingerRSIStrategy(bt.Strategy):
    """
    布林带 + RSI 双重确认策略 v4
    改进：ATR 动态止损 + 动态仓位 + EMA200 环境识别
    反转策略，保留在弱势环境中的入场能力
    """
    params = (
        ("bb_period",    20),
        ("bb_dev",      2.0),
        ("rsi_period",   14),
        ("rsi_buy",      35),
        ("rsi_sell",     65),
        ("env_period",  200),   # v4: EMA200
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
        self.env_ma = bt.indicators.EMA(self.data.close, period=self.p.env_period)
        self.atr  = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None

    def next(self):
        price = self.data.close[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        env = self.env_ma[0]
        env_tag, env_score = _market_env(price, env)

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # v4: 熊市极弱时限制
            if (price < self.boll.lines.bot[0] and self.rsi[0] < self.p.rsi_buy
                    and not (env_tag == "bear" and price < env * 0.90)):
                sig_strength = min((self.p.rsi_buy - self.rsi[0]) / 20.0, 1.0)
                adjusted_env = max(env_score, 0.5)
                target = _calc_target_pct(adjusted_env, sig_strength)
                self.order_target_percent(target=target)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} price:{price:.2f} RSI:{self.rsi[0]:.1f} 仓位:{target:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4: ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            stop = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line = max(stop, trail_stop)

            if (price > self.boll.lines.top[0] or self.rsi[0] > self.p.rsi_sell
                    or price < stop_line or self.hold_days > self.p.max_hold_days):
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} price:{price:.2f}")


# ============================================================
# 策略7：ATR 跟踪止损策略 v4（严格环境过滤 + 动态仓位 + ATR动态止损）
# ============================================================
class ATRTurtleStrategy(bt.Strategy):
    """
    海龟式 ATR 趋势跟踪策略 v4
    改进：EMA200 环境识别（仅牛市允许）+ 动态仓位 + ATR 动态止损
    趋势策略，严格限制只在牛市环境中运行
    """
    params = (
        ("entry_period",  20),
        ("exit_period",   10),
        ("atr_period",    14),
        ("atr_mult",     2.0),
        ("trend_period",  60),
        ("env_period",   200),     # v4: EMA200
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
        env_tag, env_score = _market_env(price, env)

        if not self.position:
            self.highest_held = None
            self.hold_days = 0
            is_breakout    = price >= self.highest[-1]
            is_bull_candle = self.data.close[0] >= self.data.open[0]
            is_uptrend     = price > trend
            # v4: 海龟策略在牛/中性环境允许，熊市禁止
            if is_breakout and is_bull_candle and is_uptrend and env_tag != "bear":
                sig_strength = min((price - self.highest[-1]) / (atr_val * 2) if atr_val > 0 else 0, 1.0)
                target = _calc_target_pct(env_score, max(sig_strength, 0.5))
                self.order_target_percent(target=target)
                self.entry_price  = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 突破:{price:.2f} 仓位:{target:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v4: ATR 动态止损
            dyn_mult = _dynamic_atr_stop(self.p.atr_mult, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * atr_val
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            # v4: 环境转为熊市时立即止损出场
            if env_tag == "bear":
                self.order_target_percent(target=0.0)
                if self.p.printlog:
                    print(f"[熊市止损] {self.data.datetime.date()} 价格:{price:.2f}")
                self.entry_price  = None
                self.highest_held = None
            elif price < stop_line or price < self.lowest[-1] or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} price:{price:.2f} stop:{stop_line:.2f}")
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
                   "trend_period": 60, "env_period": 200,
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
                   "rsi_threshold": 40, "env_period": 200,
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
                   "rsi_buy": 35, "rsi_sell": 65, "env_period": 200,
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
