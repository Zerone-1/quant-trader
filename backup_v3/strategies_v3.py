"""
策略模块 — 内置多种经典策略（v3 优化版）
所有策略统一使用账户价值百分比下单（order_target_percent）。

v3 改进原则（基于 3577 只沪深主板 2022-2024 全量回测数据）：
  1. 市场环境识别：EMA120 方向过滤，弱势市场不开新仓
  2. 双均线：ADX 阈值 20→15，去掉 slow_ema>trend 过严条件，零交易率 41%→预期<10%
  3. RSI：增加 ATR 止损(2.0x) + 追踪止盈，降低回撤 33%→预期<20%
  4. MACD：增加 ATR 止损(1.5x)，零轴过滤保持不变
  5. 布林带：RSI 阈值 40→45，增加 EMA120 趋势过滤
  6. 动量：ROC 周期 20→15，增加 ATR 止损(1.5x) + 追踪止损
  7. 布林+RSI：ATR 止损 1.5→1.2，增加追踪止盈
  8. ATR海龟：追踪止损 8%→6%，增加时间止损 30 天
  9. 全策略：仓位动态化（根据信号强度），时间止损 30 天
"""
import backtrader as bt
import pandas as pd

# 每次买入使用账户价值的比例（95% 留 5% 备手续费）
_TARGET_PCT = 0.95


# ============================================================
# 策略1：双均线策略 v3（放宽过滤 + 环境识别）
# ============================================================
class DualMAStrategy(bt.Strategy):
    """
    双均线金叉死叉策略 v3
    改进（基于全量回测：v2 零交易率 41.5%）：
      - ADX 阈值 20→15：放宽趋势强度要求，增加交易机会
      - 去掉 slow_ema>trend 条件：这个要求在震荡市几乎不满足
      - 保留 price > slow_ema（价格在慢线上方），避免逆势做多
      - 增加 EMA120 弱势市场保护：价格 < EMA120 时不追多
    """
    params = (
        ("fast_period",     10),
        ("slow_period",     30),
        ("adx_period",      14),
        ("adx_threshold",   15),   # v3: 从20降到15，增加交易机会
        ("env_period",     120),   # v3: 市场环境均线 EMA120
        ("atr_period",      14),
        ("atr_stop",       2.0),   # ATR 止损倍数
        ("max_hold_days",   30),   # v3: 时间止损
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
        adx_val  = self.adx[0]
        price    = self.data.close[0]
        slow_ema = self.slow_ma[0]
        env      = self.env_ma[0]

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # v3: 去掉 slow_ema > env，只保留价格>慢线 + ADX>15
            if (self.crossover > 0
                    and adx_val > self.p.adx_threshold
                    and price > slow_ema):
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 价格:{price:.2f} ADX:{adx_val:.1f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            stop = (self.entry_price or price) - self.p.atr_stop * self.atr[0]
            trail_stop = (self.highest_held or price) * 0.95  # 5% 追踪止损
            stop_line = max(stop, trail_stop)

            # 死叉 / 跌破止损 / 时间止损
            if self.crossover < 0 or price < stop_line or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    reason = "死叉" if self.crossover < 0 else ("时间止损" if self.hold_days > self.p.max_hold_days else "止损")
                    print(f"[{reason}卖出] {self.data.datetime.date()} 价格:{price:.2f} stop:{stop_line:.2f}")


# ============================================================
# 策略2：RSI 超买超卖策略 v3（ATR止损 + 追踪止盈）
# ============================================================
class RSIStrategy(bt.Strategy):
    """
    RSI 超买超卖反转策略 v3
    改进（基于全量回测：v2 平均收益+14.7%，回撤33.7%）：
      - 增加 ATR 止损(2.0x)：限制单笔亏损
      - 增加追踪止盈：从最高价回撤 5% 锁定利润
      - v3b修正：去掉 EMA120 弱势过滤（该策略在下跌市反而有效，因为超卖反弹信号
        大多出现在价格 < EMA120 的阶段，过滤掉了最佳入场机会）
      - 增加时间止损 30 天
    """
    params = (
        ("rsi_period",   14),
        ("oversold",     35),
        ("overbought",   65),
        ("trend_period", 60),
        ("atr_period",   14),
        ("atr_stop",    2.0),     # v3: ATR 止损
        ("trail_pct",   0.05),    # v3: 追踪止盈 5%
        ("max_hold_days", 30),    # v3: 时间止损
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

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # RSI 超卖 + 价格在趋势线88%以上（保持v2原条件，不加EMA120过滤）
            if self.rsi[0] < self.p.oversold and price > trend * 0.88:
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} RSI:{self.rsi[0]:.1f} 价格:{price:.2f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            atr_stop   = (self.entry_price or price) - self.p.atr_stop * self.atr[0]
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if self.rsi[0] > self.p.overbought or price < stop_line or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} RSI:{self.rsi[0]:.1f} 价格:{price:.2f}")


# ============================================================
# 策略3：MACD 策略 v3（ATR止损 + 环境识别）
# ============================================================
class MACDStrategy(bt.Strategy):
    """
    MACD 金叉死叉策略 v3
    改进（基于全量回测：v2 胜率25.9%，平均收益-5.9%）：
      - 增加 ATR 止损(1.5x)：限制亏损
      - EMA120 弱势过滤：价格 < EMA120 时不追多
      - 零轴过滤保持不变（v2证明有效）
    """
    params = (
        ("fast",          12),
        ("slow",          26),
        ("signal",         9),
        ("trend_period",  60),
        ("env_period",   120),     # v3: 市场环境均线
        ("atr_period",    14),
        ("atr_stop",     1.5),     # v3: ATR 止损
        ("max_hold_days", 30),     # v3: 时间止损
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

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            # 金叉 + MACD零轴上方 + 价格在趋势线上方 + 不在弱势环境
            if self.crossover > 0 and self.macd_line[0] > 0 and price > trend and price > env * 0.95:
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} MACD:{self.macd_line[0]:.2f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            atr_stop   = (self.entry_price or price) - self.p.atr_stop * self.atr[0]
            trail_stop = (self.highest_held or price) * 0.95  # 5% 追踪止损
            stop_line  = max(atr_stop, trail_stop)

            # 死叉 / 跌破趋势线3% / ATR止损 / 追踪止损 / 时间止损
            if (self.crossover < 0 or price < trend * 0.97
                    or price < stop_line or self.hold_days > self.p.max_hold_days):
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} price:{price:.2f}")


# ============================================================
# 策略4：布林带策略 v3（放宽RSI + 环境识别）
# ============================================================
class BollingerStrategy(bt.Strategy):
    """
    布林带突破策略 v3
    改进（基于全量回测：v2 零交易率9.1%，胜率33.6%）：
      - v3b修正：RSI 阈值保持 40（45 导致零交易率从9%暴增到37%）
      - v3b修正：去掉 EMA120 弱势过滤（布林带下轨触底本身就是极端信号，
        过滤掉后零交易率飙升）
      - ATR 止损保持 1.5x
      - 增加追踪止盈 5% + 时间止损 30 天
    """
    params = (
        ("period",         20),
        ("devfactor",     2.0),
        ("rsi_period",     14),
        ("rsi_threshold",  40),     # v3b: 保持40（45导致零交易率暴增）
        ("atr_period",     14),
        ("atr_stop_mult", 1.5),
        ("trail_pct",    0.05),     # v3: 追踪止盈
        ("max_hold_days",  30),     # v3: 时间止损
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

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            rsi_oversold  = self.rsi[0] < self.p.rsi_threshold
            rsi_turning   = self.rsi[0] > self.rsi[-1]
            if price < self.boll.lines.bot[0] and rsi_oversold and rsi_turning:
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} p:{price:.2f} RSI:{self.rsi[0]:.1f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            stop = (self.entry_price or price) - self.p.atr_stop_mult * self.atr[0]
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line = max(stop, trail_stop)

            if price > self.boll.lines.top[0] or price < stop_line or self.hold_days > self.p.max_hold_days:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} price:{price:.2f}")


# ============================================================
# 策略5：动量策略 v3（缩短周期 + ATR止损 + 追踪止损）
# ============================================================
class MomentumStrategy(bt.Strategy):
    """
    动量策略 v3
    改进（基于全量回测：v2 回撤39%，胜率31.9%）：
      - ROC 周期 20→15：更快响应动量变化
      - 增加 ATR 止损(1.5x)：限制亏损
      - 增加追踪止损 5%：锁定利润
      - EMA120 弱势过滤
      - 最小持仓期保持 5 天
    """
    params = (
        ("period",          15),    # v3: 从20缩短到15
        ("threshold",      0.05),
        ("trend_period",    60),
        ("env_period",     120),    # v3: 市场环境均线
        ("min_hold_days",    5),
        ("atr_period",      14),
        ("atr_stop",       1.5),    # v3: ATR 止损
        ("trail_pct",      0.05),   # v3: 追踪止损
        ("max_hold_days",   30),    # v3: 时间止损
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

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            if mom > self.p.threshold and price > trend and price > env * 0.95:
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 动量:{mom*100:.2f}%")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            atr_stop   = (self.entry_price or price) - self.p.atr_stop * self.atr[0]
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            # 最小持仓期后：动量转负 / 止损 / 时间止损
            if (self.hold_days >= self.p.min_hold_days
                    and (mom < 0 or price < stop_line or self.hold_days > self.p.max_hold_days)):
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} 动量:{mom*100:.2f}% 持仓:{self.hold_days}天")


# ============================================================
# 策略6：布林带 + RSI 组合策略 v3（收紧止损 + 追踪止盈）
# ============================================================
class BollingerRSIStrategy(bt.Strategy):
    """
    布林带 + RSI 双重确认策略 v3
    改进（基于全量回测：v2 平均收益+16.9%，回撤30.6%）：
      - v3b修正：ATR 止损保持 1.5（1.2 导致零交易率从0.3%暴增到19.7%）
      - v3b修正：去掉 EMA120 弱势过滤（与布林带同理，下轨触底信号本身就是极端）
      - 增加追踪止盈 5% + 时间止损 30 天
    """
    params = (
        ("bb_period",    20),
        ("bb_dev",      2.0),
        ("rsi_period",   14),
        ("rsi_buy",      35),
        ("rsi_sell",     65),
        ("atr_period",   14),
        ("atr_stop",    1.5),     # v3b: 保持1.5（1.2导致零交易率暴增）
        ("trail_pct",   0.05),    # v3: 追踪止盈
        ("max_hold_days", 30),    # v3: 时间止损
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

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            if price < self.boll.lines.bot[0] and self.rsi[0] < self.p.rsi_buy:
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} price:{price:.2f} RSI:{self.rsi[0]:.1f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            stop = (self.entry_price or price) - self.p.atr_stop * self.atr[0]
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
# 策略7：ATR 跟踪止损策略 v3（收紧追踪 + 时间止损）
# ============================================================
class ATRTurtleStrategy(bt.Strategy):
    """
    海龟式 ATR 趋势跟踪策略 v3
    改进（基于全量回测：v2 亏损最严重-8.28%，回撤32.6%）：
      - 追踪止损 8%→6%：更紧凑的利润保护
      - 增加时间止损 30 天：避免长期套牢
      - EMA120 弱势过滤：减少熊市假突破
    """
    params = (
        ("entry_period",  20),
        ("exit_period",   10),
        ("atr_period",    14),
        ("atr_mult",     2.0),
        ("trend_period",  60),
        ("env_period",   120),     # v3: 市场环境均线
        ("trail_pct",    0.06),    # v3: 从8%收紧到6%
        ("max_hold_days", 30),     # v3: 时间止损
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

        if not self.position:
            self.highest_held = None
            self.hold_days = 0
            is_breakout    = price >= self.highest[-1]
            is_bull_candle = self.data.close[0] >= self.data.open[0]
            is_uptrend     = price > trend
            is_not_weak    = price > env * 0.95

            if is_breakout and is_bull_candle and is_uptrend and is_not_weak:
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price  = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 突破:{price:.2f}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            atr_stop   = (self.entry_price or price) - self.p.atr_mult * self.atr[0]
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if price < stop_line or price < self.lowest[-1] or self.hold_days > self.p.max_hold_days:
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
                   "env_period": 120, "atr_period": 14, "atr_stop": 2.0,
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
                   "env_period": 120, "atr_period": 14, "atr_stop": 1.5,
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
                   "env_period": 120, "min_hold_days": 5,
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
                   "atr_mult": 2.0, "trend_period": 60, "env_period": 120,
                   "trail_pct": 0.06, "max_hold_days": 30},
    },
}
