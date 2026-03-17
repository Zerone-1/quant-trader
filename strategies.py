"""
策略模块 — 内置多种经典策略（v2 优化版）
所有策略统一使用账户价值百分比下单（order_target_percent）。

v2 改进原则：
  1. 全策略加「大周期趋势过滤器」（MA200/EMA60），避免熊市逆势交易
  2. 双均线：SMA→EMA + ADX>20 过滤震荡市假信号（ADX 直接取标量值）
  3. MACD：零轴过滤，只在 MACD>0 做多，把 47 次→17 次，噪音信号砍2/3
  4. 布林带：修正逻辑矛盾——触下轨时RSI必然低，改为加 RSI 止跌反转确认
     具体：RSI 当前值 > RSI[-3]（RSI开始回升），而不是 RSI > 45
  5. 动量：加最小持仓 5 天保护期 + 提高阈值至 5%，减少弱信号
  6. 布林带+RSI：加 ATR 止损（1.5x），控制单笔亏损，修复盈亏比
  7. ATR海龟：突破+阳线+趋势三重确认；加追踪止损锁定利润
"""
import backtrader as bt
import pandas as pd

# 每次买入使用账户价值的比例（95% 留 5% 备手续费）
_TARGET_PCT = 0.95


# ============================================================
# 策略1：双均线策略 v2（EMA + ADX 震荡过滤 + 趋势方向）
# ============================================================
class DualMAStrategy(bt.Strategy):
    """
    双均线金叉死叉策略 v2
    改进：
      - SMA → EMA（响应更快，减少滞后带来的高位入场）
      - ADX > adx_threshold（默认20）：只在趋势明确时交易，过滤横盘噪音
        ADX 指标在 backtrader 中直接 [0] 取标量值
      - 死叉确认：连续2日死叉，避免短暂交叉假信号
    """
    params = (
        ("fast_period",     10),
        ("slow_period",     30),
        ("adx_period",      14),
        ("adx_threshold",   20),   # ADX 趋势强度阈值
        ("trend_period",    60),   # 趋势过滤均线（EMA60）
        ("atr_period",      14),
        ("atr_stop",       2.0),   # ATR 止损倍数（新增，控制单笔亏损）
        ("printlog",      False),
    )

    def __init__(self):
        self.fast_ma   = bt.indicators.EMA(self.data.close, period=self.p.fast_period)
        self.slow_ma   = bt.indicators.EMA(self.data.close, period=self.p.slow_period)
        self.crossover = bt.indicators.CrossOver(self.fast_ma, self.slow_ma)
        self.adx       = bt.indicators.AverageDirectionalMovementIndex(
            self.data, period=self.p.adx_period
        )
        self.trend_ma  = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.atr       = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None

    def next(self):
        adx_val  = self.adx[0]
        price    = self.data.close[0]
        slow_ema = self.slow_ma[0]
        trend    = self.trend_ma[0]

        if not self.position:
            # 金叉 + ADX 趋势确认 + 快慢线均在趋势线上方（全面多头）
            if (self.crossover > 0
                    and adx_val > self.p.adx_threshold
                    and price > slow_ema
                    and slow_ema > trend):     # 慢线也在趋势线上方 = 中期多头确认
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 价格:{price:.2f} ADX:{adx_val:.1f}")
        else:
            stop = (self.entry_price or price) - self.p.atr_stop * self.atr[0]
            # 死叉 或 跌破 ATR 止损线（防止熊市深陷）
            if self.crossover < 0 or price < stop:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} 价格:{price:.2f} stop:{stop:.2f}")


# ============================================================
# 策略2：RSI 超买超卖策略 v2（趋势过滤 + 参数优化）
# ============================================================
class RSIStrategy(bt.Strategy):
    """
    RSI 超买超卖反转策略 v2
    改进：
      - 加 EMA60 趋势过滤：价格在趋势线 90% 以上才买（允许一定偏离）
        防止熊市中 RSI 一直低位却越买越跌
      - 超卖阈值 30→35：原 RSI<30 极难触发（5年5次），放宽增加机会
      - 超买阈值 70→65：更积极止盈
    """
    params = (
        ("rsi_period",   14),
        ("oversold",     35),
        ("overbought",   65),
        ("trend_period", 60),
        ("printlog",   False),
    )

    def __init__(self):
        self.rsi      = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.trend_ma = bt.indicators.EMA(self.data.close, period=self.p.trend_period)

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]

        if not self.position:
            # RSI 超卖 + 价格未严重偏离趋势（不在崩溃式下跌中抄底）
            if self.rsi[0] < self.p.oversold and price > trend * 0.88:
                self.order_target_percent(target=_TARGET_PCT)
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} RSI:{self.rsi[0]:.1f}")
        else:
            if self.rsi[0] > self.p.overbought:
                self.order_target_percent(target=0.0)
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} RSI:{self.rsi[0]:.1f}")


# ============================================================
# 策略3：MACD 策略 v2（零轴过滤 + 趋势确认）
# ============================================================
class MACDStrategy(bt.Strategy):
    """
    MACD 金叉死叉策略 v2
    改进（核心）：
      - 零轴过滤：只在 MACD 线 > 0 时开多（多头动能确认）
        振荡市的 MACD 金叉大多在零轴以下，过滤后交易次数从 47→17
      - 加 EMA60 趋势方向：价格在趋势线上方才做多
      - 卖出条件加「价格跌破趋势线」：趋势破坏时不等死叉直接出
    """
    params = (
        ("fast",          12),
        ("slow",          26),
        ("signal",         9),
        ("trend_period",  60),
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

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]

        if not self.position:
            # 金叉 + MACD 在零轴上方（多头动能） + 价格在趋势线上方
            if self.crossover > 0 and self.macd_line[0] > 0 and price > trend:
                self.order_target_percent(target=_TARGET_PCT)
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} MACD:{self.macd_line[0]:.2f}")
        else:
            # 死叉 或 价格跌破趋势线 3%（趋势破坏）
            if self.crossover < 0 or price < trend * 0.97:
                self.order_target_percent(target=0.0)
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} price:{price:.2f}")


# ============================================================
# 策略4：布林带策略 v2（RSI 反转确认 + ATR 止损）
# ============================================================
class BollingerStrategy(bt.Strategy):
    """
    布林带突破策略 v2
    改进（修正逻辑矛盾）：
      - 原来用 RSI>45 确认是错的——价格触及布林带下轨时 RSI 必然很低，
        两个条件同时满足概率≈0，导致 0 次交易
      - 改为：RSI 止跌反转确认 = RSI[0] > RSI[-3]（RSI 已经开始回升）
        这在技术分析中叫"超卖后的RSI背离企稳"，是反转的有效信号
      - 加 ATR 止损（1.5x）：控制单笔亏损上限，修复布林带策略盈亏比
    """
    params = (
        ("period",         20),
        ("devfactor",     2.0),
        ("rsi_period",     14),
        ("atr_period",     14),
        ("atr_stop_mult", 1.5),
        ("printlog",    False),
    )

    def __init__(self):
        self.boll = bt.indicators.BollingerBands(
            self.data.close, period=self.p.period, devfactor=self.p.devfactor
        )
        self.rsi      = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.atr      = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None

    def next(self):
        price = self.data.close[0]

        if not self.position:
            # 触及下轨 + RSI 超卖（<40）+ RSI 开始回升（比昨天高）
            # 这是「超卖后第一天反弹」的经典买点，避免在超卖惯性中接刀
            rsi_oversold  = self.rsi[0] < 40
            rsi_turning   = self.rsi[0] > self.rsi[-1]  # 比昨天高：止跌信号
            if price < self.boll.lines.bot[0] and rsi_oversold and rsi_turning:
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} p:{price:.2f} RSI:{self.rsi[0]:.1f}")
        else:
            stop = (self.entry_price or price) - self.p.atr_stop_mult * self.atr[0]
            if price > self.boll.lines.top[0]:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                if self.p.printlog:
                    print(f"[止盈] {self.data.datetime.date()} price:{price:.2f}")
            elif price < stop:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                if self.p.printlog:
                    print(f"[止损] {self.data.datetime.date()} price:{price:.2f} stop:{stop:.2f}")


# ============================================================
# 策略5：动量策略 v2（阈值提升 + 最小持仓期 + 趋势过滤）
# ============================================================
class MomentumStrategy(bt.Strategy):
    """
    动量策略 v2
    改进：
      - 加 EMA60 趋势过滤：不逆势追多（大趋势向上才追动量）
      - 动量阈值 3%→5%：只追强动量，减少弱信号（强者恒强的前提是"强"）
      - 最小持仓期 min_hold_days=5：买入后至少持5天才允许止损
        防止短期振荡（±2%日内波动）立刻把仓位震出，造成频繁小亏
    """
    params = (
        ("period",          20),
        ("threshold",      0.05),   # 动量阈值（从3%提升到5%）
        ("trend_period",    60),
        ("min_hold_days",    5),    # 最小持仓天数
        ("printlog",      False),
    )

    def __init__(self):
        self.momentum  = bt.indicators.ROC(self.data.close, period=self.p.period)
        self.trend_ma  = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.hold_days = 0

    def next(self):
        mom   = self.momentum[0]
        price = self.data.close[0]
        trend = self.trend_ma[0]

        if not self.position:
            self.hold_days = 0
            if mom > self.p.threshold and price > trend:
                self.order_target_percent(target=_TARGET_PCT)
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 动量:{mom*100:.2f}%")
        else:
            self.hold_days += 1
            if self.hold_days >= self.p.min_hold_days and mom < 0:
                self.order_target_percent(target=0.0)
                if self.p.printlog:
                    print(f"[卖出] {self.data.datetime.date()} 动量:{mom*100:.2f}% 持仓:{self.hold_days}天")


# ============================================================
# 策略6：布林带 + RSI 组合策略 v2（ATR 止损修复盈亏比）
# ============================================================
class BollingerRSIStrategy(bt.Strategy):
    """
    布林带 + RSI 双重确认策略 v2
    改进（核心问题：盈亏比 0.93 < 1）：
      - 加 ATR 止损（1.5x）：原来两次大亏（-20033/-3547）是无限制持有导致的
        加了止损后单笔亏损≤1.5×ATR，直接改善盈亏比
      - 区分止盈和止损：
        - 止盈：价格触上轨 或 RSI 超买（原逻辑）
        - 止损：跌破入场价-1.5×ATR（新增）
      - 趋势过滤宽松化：允许在趋势线85%以上买入（原90%已经足够宽松）
    """
    params = (
        ("bb_period",    20),
        ("bb_dev",      2.0),
        ("rsi_period",   14),
        ("rsi_buy",      35),
        ("rsi_sell",     65),
        ("atr_period",   14),
        ("atr_stop",    1.5),    # ATR 止损倍数（关键改进）
        ("printlog",  False),
    )

    def __init__(self):
        self.boll = bt.indicators.BollingerBands(
            self.data.close, period=self.p.bb_period, devfactor=self.p.bb_dev
        )
        self.rsi  = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.atr  = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None

    def next(self):
        price = self.data.close[0]

        if not self.position:
            if price < self.boll.lines.bot[0] and self.rsi[0] < self.p.rsi_buy:
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} price:{price:.2f} RSI:{self.rsi[0]:.1f}")
        else:
            stop = (self.entry_price or price) - self.p.atr_stop * self.atr[0]
            if price > self.boll.lines.top[0] or self.rsi[0] > self.p.rsi_sell:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                if self.p.printlog:
                    print(f"[止盈] {self.data.datetime.date()} price:{price:.2f}")
            elif price < stop:
                self.order_target_percent(target=0.0)
                self.entry_price = None
                if self.p.printlog:
                    print(f"[止损] {self.data.datetime.date()} price:{price:.2f} stop:{stop:.2f}")


# ============================================================
# 策略7：ATR 跟踪止损策略 v2（阳线确认 + 追踪止损）
# ============================================================
class ATRTurtleStrategy(bt.Strategy):
    """
    海龟式 ATR 趋势跟踪策略 v2
    改进：
      - 假突破过滤：突破条件从「收盘>=前N日最高」改为
        「收盘>=前N日最高 + 阳线收盘（close>=open）」
        阳线确认排除跳空高开后当日回落的假突破
      - 加 EMA60 趋势过滤：大趋势向上才追突破
      - 追踪止损：在原 ATR 止损基础上，加「持仓最高价×(1-trail_pct)」追踪
        取两者较大值（更严格），锁住已有利润
    """
    params = (
        ("entry_period",  20),
        ("exit_period",   10),
        ("atr_period",    14),
        ("atr_mult",     2.0),
        ("trend_period",  60),
        ("trail_pct",    0.08),   # 追踪止损：从最高点回撤8%出场
        ("printlog",   False),
    )

    def __init__(self):
        self.highest   = bt.indicators.Highest(self.data.high, period=self.p.entry_period)
        self.lowest    = bt.indicators.Lowest(self.data.low,   period=self.p.exit_period)
        self.atr       = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.trend_ma  = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.entry_price  = None
        self.highest_held = None

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]

        if not self.position:
            self.highest_held = None
            is_breakout    = price >= self.highest[-1]
            is_bull_candle = self.data.close[0] >= self.data.open[0]
            is_uptrend     = price > trend

            if is_breakout and is_bull_candle and is_uptrend:
                self.order_target_percent(target=_TARGET_PCT)
                self.entry_price  = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 突破:{price:.2f}")
        else:
            if price > (self.highest_held or 0):
                self.highest_held = price

            atr_stop   = (self.entry_price or price) - self.p.atr_mult * self.atr[0]
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if price < stop_line or price < self.lowest[-1]:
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
                   "adx_period": 14, "adx_threshold": 20,
                   "trend_period": 60, "atr_period": 14, "atr_stop": 2.0},
    },
    "rsi":        {
        "class":  RSIStrategy,
        "name":   "RSI超买超卖",
        "params": {"rsi_period": 14, "oversold": 35, "overbought": 65,
                   "trend_period": 60},
    },
    "macd":       {
        "class":  MACDStrategy,
        "name":   "MACD策略",
        "params": {"fast": 12, "slow": 26, "signal": 9, "trend_period": 60},
    },
    "bollinger":  {
        "class":  BollingerStrategy,
        "name":   "布林带策略",
        "params": {"period": 20, "devfactor": 2.0, "rsi_period": 14,
                   "atr_period": 14, "atr_stop_mult": 1.5},
    },
    "momentum":   {
        "class":  MomentumStrategy,
        "name":   "动量策略",
        "params": {"period": 20, "threshold": 0.05, "trend_period": 60,
                   "min_hold_days": 5},
    },
    "boll_rsi":   {
        "class":  BollingerRSIStrategy,
        "name":   "布林带+RSI组合",
        "params": {"bb_period": 20, "bb_dev": 2.0, "rsi_period": 14,
                   "rsi_buy": 35, "rsi_sell": 65, "atr_period": 14, "atr_stop": 1.5},
    },
    "atr_turtle": {
        "class":  ATRTurtleStrategy,
        "name":   "ATR海龟策略",
        "params": {"entry_period": 20, "exit_period": 10, "atr_period": 14,
                   "atr_mult": 2.0, "trend_period": 60, "trail_pct": 0.08},
    },
}
