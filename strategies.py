"""
策略模块 — v13 回测精度+风控增强
在 v12 基础上进行7项改进：

v13 改动清单：
  1. 【P0-A】反转策略动态门槛：震荡市(ADX<20)单反转信号+趋势确认可入场（替代固定≥2个硬性要求）
  2. 【P0-B】安全期利润保护：盈利>5%时允许从最高点回撤6%止盈（防快涨后回吐）
  3. 【P0-C】极端波动止损归为趋势破坏：重置_prev_cross缓存（修复潜在金叉信号丢失）
  4. 【P0-D】组合策略ATR仓位叠加：三档仓位(90/70/50)与ATR动态仓位取min
  5. 【P1-E】数据复权：A股从前复权改为后复权（回测价格=实际价格）
  6. 【P1-F】真实佣金模型：券商万三(双向)+印花税千一(仅卖出)+过户费万0.5(双向)
  7. 【P1-G】EMA200斜率辅助熊市判断：EMA200上升时放宽阈值到15%

v12 改动清单：
  1. 【核心】分策略退出：根据入场事件类型（趋势/回调/反转/混合）使用不同的退出参数
     - 趋势入场(dual_ma/macd/momentum/atr_turtle)：宽追踪止损+长持有，让利润充分奔跑
     - 回调入场(pullback)：快速止盈目标+中长持有
     - 反转入场(rsi/bollinger/boll_rsi)：均值回归退出(RSI>50)+短持有+宽追踪
     - 混合入场(趋势+反转)：折中参数

v11 继承清单：
  1. 涨跌停过滤：涨停禁止追涨入场，跌停禁止买入（防T+1无法卖出）
  2. 隔夜跳空过滤：入场前检测跳空幅度>3%时放弃入场
  3. 动量事件驱动：组合策略中动量从状态信号改为突破瞬间事件触发
  4. 指数硬过滤：组合策略增加指数EMA60/EMA200硬性门槛
  5. ATR加入隔夜波动：真实ATR = max(常规ATR, 隔夜跳空幅度)

v10 继承清单：
  - _EntryManager: 8个独立策略冷却期
  - _atr_position_size: ATR动态仓位
  - CombinedStrategy: 评分精选+分级入场+移动止盈止损+连亏暂停

v5 继承清单（不动原有7个策略）：
  1. RSI: 超卖阈值35、超买阈值65、EMA60趋势过滤
  2. 布林带: RSI<40+RSI拐头确认、ATR止损
  3. 布林+RSI: ATR止损1.5x、区分止盈/止损
  4. MACD: 零轴过滤、EMA60确认、EMA60×0.97止损
  5. 双均线: ADX阈值20、慢线在EMA60上方
  6. 动量: 最小持仓7天
  7. ATR海龟: 阳线确认+EMA60+追踪止损8%

v6 新增：
  8. CombinedStrategy: 7策略组合 + 市场状态动态权重
     v6.1: 事件驱动信号 + 冷却期 + 最小信号数
     v6.2: 评分精选体系 + 分级入场 + 移动止盈止损 + 连亏暂停
"""
import backtrader as bt
import pandas as pd


# ============================================================
# 通用工具函数（继承v4c）
# ============================================================

def _market_env(price, ema200, ema200_prev=None):
    """根据 EMA200 判断市场环境（仅趋势策略使用）。
    
    v13增强：EMA200下降时放宽熊市阈值到15%
    EMA200上升趋势中的正常回调（跌破10%）不应判定为熊市。
    """
    bear_threshold = 0.90
    # v13: EMA200下降（趋势确认走坏）时保持10%阈值
    # EMA200上升（趋势仍在）时放宽到15%（允许更大回调）
    if ema200_prev is not None and ema200_prev > 0:
        if ema200 > ema200_prev:
            bear_threshold = 0.85  # EMA200上升→放宽，允许跌15%
    if price > ema200 * 1.10:
        return "bull", 1.0
    elif price < ema200 * bear_threshold:
        return "bear", 0.4
    else:
        return "neutral", 0.7


def _dynamic_atr_stop(base_mult, atr_pct):
    """趋势策略ATR止损：高波动收紧×0.7，低波动放宽×1.3"""
    if atr_pct > 0.04:
        return base_mult * 0.7
    elif atr_pct > 0.025:
        return base_mult * 1.0
    else:
        return base_mult * 1.3


def _dynamic_atr_stop_reversal(base_mult, atr_pct):
    """反转策略ATR止损：高波动放宽×1.3（反弹需空间），低波动收紧×0.8"""
    if atr_pct > 0.04:
        return base_mult * 1.3
    elif atr_pct > 0.025:
        return base_mult * 1.0
    else:
        return base_mult * 0.8


# ============================================================
# v11: A股适配函数（涨跌停 + 隔夜跳空 + 指数过滤）
# ============================================================

def _is_limit_up(price, high, threshold=0.998):
    """
    v11: 涨停检测
    当收盘价接近最高价时视为涨停，此时追涨入场风险极高（T+1无法卖出）。
    
    Args:
        price: 当日收盘价
        high: 当日最高价
        threshold: 判定阈值，默认0.998（收盘价≥最高价99.8%视为涨停）
    """
    if high <= 0:
        return False
    return price >= high * threshold


def _is_limit_down(price, low, threshold=1.002):
    """
    v11: 跌停检测
    当收盘价接近最低价时视为跌停，此时买入风险极高。
    
    Args:
        price: 当日收盘价
        low: 当日最低价
        threshold: 判定阈值，默认1.002（收盘价≤最低价100.2%视为跌停）
    """
    if low <= 0:
        return False
    return price <= low * threshold


def _overnight_gap_risk(open_price, prev_close):
    """
    v11: 隔夜跳空风险检测
    A股T+1制度下，当天买入次日才能卖出。
    如果跳空幅度过大，次日可能继续跳空导致实际亏损远超预期止损。
    
    Args:
        open_price: 当日开盘价
        prev_close: 前一交易日收盘价
    
    Returns:
        float: 跳空幅度（绝对值，0~1）
    """
    if not prev_close or prev_close <= 0:
        return 0.0
    return abs(open_price - prev_close) / prev_close


def _enhanced_atr(atr_val, open_price, prev_close, price):
    """
    v11: 增强型ATR（加入隔夜波动）
    真实风险 = max(常规ATR, 隔夜跳空幅度)
    
    Args:
        atr_val: 常规ATR值
        open_price: 当日开盘价
        prev_close: 前一交易日收盘价
        price: 当前价格（用于计算ATR百分比）
    
    Returns:
        float: 增强后的ATR值
    """
    overnight_gap = _overnight_gap_risk(open_price, prev_close)
    if price > 0:
        overnight_vol = overnight_gap * price  # 转换为价格单位的波动
    else:
        overnight_vol = 0
    return max(atr_val, overnight_vol)


# ============================================================
# v10: 公共入场管理函数（冷却期 + ATR动态仓位）
# ============================================================

class _EntryManager:
    """
    v10: 独立策略的入场管理器
    统一管理冷却期和ATR动态仓位，替代每个策略各自硬编码。

    解决的问题：
    1. 独立策略没有冷却期 → 止盈后立即追高（寒武纪动量09-01止盈+116%，09-02全仓追高被套）
    2. 所有策略统一90%仓位 → 高波动股全仓入场风险过大
    """
    def __init__(self):
        self._cooldown = 0

    def tick_cooldown(self):
        """每日调用，递减冷却期"""
        if self._cooldown > 0:
            self._cooldown -= 1
            return True  # 仍在冷却中
        return False  # 冷却结束

    def set_cooldown(self, reason: str, atr_pct: float = 0.03):
        """
        v10.1 调优：缩短冷却期，只在大亏后冷却
        v10原版冷却期过强（ATR海龟-5.26%），大幅缩短：
        - 止盈：0天（允许立即重入，让利润奔跑）
        - 硬止损/熊市：5天（大亏后冷静）
        - 一般止损：3天
        - 超期/其他：2天
        """
        if "止盈" in reason or "盈利" in reason:
            self._cooldown = 0  # 止盈后不冷却
        elif "硬止损" in reason or "熊市" in reason:
            self._cooldown = 5
        elif "ATR止损" in reason or "止损" in reason:
            self._cooldown = 3
        else:
            self._cooldown = 2

    @property
    def in_cooldown(self):
        return self._cooldown > 0


def _atr_position_size(price: float, atr_val: float,
                       base_pct: float = 0.90, min_pct: float = 0.60,
                       open_price: float = 0, prev_close: float = 0) -> float:
    """
    v10: ATR动态仓位 + v11: 隔夜波动增强
    高波动降仓，低波动正常仓位。

    | ATR占比   | 风险等级 | 仓位上限 |
    |-----------|---------|---------|
    | < 2.5%    | 低波动   | base_pct(90%) |
    | 2.5%-4%   | 中波动   | 75% |
    | > 4%      | 高波动   | min_pct(默认60%) |

    v10.2: 新增 min_pct 参数，动量策略传 0.75 避免过度降仓。
    v11: 新增 open_price/prev_close，使用增强ATR（含隔夜跳空）计算仓位。
    """
    if price <= 0:
        return base_pct
    # v11: 使用增强ATR（考虑隔夜跳空）
    effective_atr = _enhanced_atr(atr_val, open_price, prev_close, price)
    atr_pct = effective_atr / price
    if atr_pct > 0.04:
        return min(base_pct, min_pct)
    elif atr_pct > 0.025:
        return min(base_pct, 0.75)
    else:
        return base_pct


# ============================================================
# 策略1：双均线策略 v5 → v10
# ============================================================
class DualMAStrategy(bt.Strategy):
    """
    双均线金叉死叉策略 v5
    v5 改进：ADX阈值15→20（过滤振荡市噪音）+ 慢线须在EMA60上方（趋势方向确认）
    继承v4c：EMA200熊市空仓 + ATR动态止损 + 固定90%仓位
    """
    params = (
        ("fast_period",     10),
        ("slow_period",     30),
        ("adx_period",      14),
        ("adx_threshold",   20),       # v5: 15→20，过滤振荡市噪音
        ("env_period",     200),
        ("trend_period",    60),       # v5: 新增EMA60趋势过滤
        ("atr_period",      14),
        ("atr_stop",       2.0),
        ("trail_pct",     0.06),       # v5: 5%→6%
        ("max_hold_days",   45),       # v5: 30→45天，让利润更充分奔跑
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
        self.trend_ma  = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.atr       = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None
        self._em = _EntryManager()  # v10

    def next(self):
        price    = self.data.close[0]
        atr_val  = self.atr[0] or 0.0001
        atr_pct  = atr_val / price if price > 0 else 0
        env      = self.env_ma[0]
        env_tag, _ = _market_env(price, env, self.env_ma[-1])
        trend    = self.trend_ma[0]

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            if self._em.tick_cooldown():
                return
            # v11: 涨跌停过滤
            if _is_limit_up(price, self.data.high[0]):
                return  # 涨停不追涨
            if _is_limit_down(price, self.data.low[0]):
                return  # 跌停不买入
            # v11: 隔夜跳空过滤
            if _overnight_gap_risk(self.data.open[0], self.data.close[-1]) > 0.03:
                return  # 跳空>3%放弃入场
            if (self.crossover > 0
                    and self.adx[0] > self.p.adx_threshold
                    and self.slow_ma[0] > trend
                    and env_tag != "bear"):
                # v11: ATR动态仓位使用增强ATR
                pos_size = _atr_position_size(price, atr_val,
                                              open_price=self.data.open[0],
                                              prev_close=self.data.close[-1])
                self.order_target_percent(target=pos_size)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 价格:{price:.2f} ADX:{self.adx[0]:.1f} 仓位:{pos_size:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v11: 使用增强ATR计算止损（含隔夜跳空）
            eff_atr = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            stop = (self.entry_price or price) - dyn_mult * eff_atr
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line = max(stop, trail_stop)

            if env_tag == "bear":
                self._em.set_cooldown("熊市清仓", atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
            elif self.crossover < 0 or price < stop_line or self.hold_days > self.p.max_hold_days:
                reason = "死叉" if self.crossover < 0 else ("止损" if price < stop_line else f"超期{self.hold_days}天")
                self._em.set_cooldown(reason, atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
# ============================================================
class RSIStrategy(bt.Strategy):
    """
    RSI 超买超卖反转策略 v14
    v13→v14 P0级改进（基于创业板10股10年诊断：9/10亏损）：
      1. ADX趋势强度过滤：ADX<15时禁用（无趋势市场RSI超卖无意义）
      2. 趋势过滤收紧：EMA60*0.88→EMA60*0.92（拒绝更深接刀）
      3. 量能确认：成交量>20日均量的80%（需有量能配合反弹才有效）
      4. 硬止损收紧：ATR 2.0x→1.8x（截断亏损更快）
    """
    params = (
        ("rsi_period",   14),
        ("oversold",     35),
        ("overbought",   65),
        ("trend_period", 60),
        ("adx_period",   14),      # v14: ADX趋势强度
        ("adx_min",      15),      # v14: ADX最低阈值
        ("vol_period",   20),      # v14: 成交量均线
        ("vol_min_ratio",0.80),    # v14: 成交量/均量最低比
        ("trend_floor",  0.92),    # v14: EMA60趋势底线(原0.88)
        ("atr_period",   14),
        ("atr_stop",    1.8),      # v14: 2.0→1.8
        ("trail_pct",   0.06),
        ("max_hold_days", 45),
        ("printlog",   False),
    )

    def __init__(self):
        self.rsi      = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.trend_ma = bt.indicators.EMA(self.data.close, period=self.p.trend_period)
        self.adx      = bt.indicators.AverageDirectionalMovementIndex(
            self.data, period=self.p.adx_period)
        self.vol_ma   = bt.indicators.SMA(self.data.volume, period=self.p.vol_period)
        self.atr      = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None
        self._em = _EntryManager()  # v10

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        adx_val = self.adx[0] or 0
        vol_ratio = self.data.volume[0] / self.vol_ma[0] if self.vol_ma[0] > 0 else 0

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            if self._em.tick_cooldown():
                return
            # v11: 涨跌停过滤
            if _is_limit_up(price, self.data.high[0]):
                return
            if _is_limit_down(price, self.data.low[0]):
                return
            # v11: 隔夜跳空过滤
            if _overnight_gap_risk(self.data.open[0], self.data.close[-1]) > 0.03:
                return
            # v14: ADX趋势强度过滤（无趋势市场RSI超卖无反弹动力）
            if adx_val < self.p.adx_min:
                return
            # v14: 量能确认（无量反弹不可靠）
            if vol_ratio < self.p.vol_min_ratio:
                return
            if self.rsi[0] < self.p.oversold and price > trend * self.p.trend_floor:
                pos_size = _atr_position_size(price, atr_val,
                                              open_price=self.data.open[0],
                                              prev_close=self.data.close[-1])
                self.order_target_percent(target=pos_size)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} RSI:{self.rsi[0]:.1f} ADX:{adx_val:.1f} 量比:{vol_ratio:.2f} 仓位:{pos_size:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v11: 使用增强ATR
            eff_atr = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            dyn_mult = _dynamic_atr_stop_reversal(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * eff_atr
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if self.rsi[0] > self.p.overbought or price < stop_line or self.hold_days > self.p.max_hold_days:
                reason = "止盈" if self.rsi[0] > self.p.overbought else ("止损" if price < stop_line else f"超期{self.hold_days}天")
                self._em.set_cooldown(reason, atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略3：MACD 策略 v5
# ============================================================
class MACDStrategy(bt.Strategy):
    """
    MACD 金叉死叉策略 v5
    v4c已实现改进：MACD零轴上方过滤、EMA60趋势确认、EMA60×0.97额外止损
    v5微调：追踪止损5%→6%、最大持仓30→45天
    """
    params = (
        ("fast",          12),
        ("slow",          26),
        ("signal",         9),
        ("trend_period",  60),
        ("env_period",   200),
        ("atr_period",    14),
        ("atr_stop",     1.5),
        ("trail_pct",    0.06),       # v5: 5%→6%
        ("max_hold_days", 45),       # v5: 30→45天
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
        self._em = _EntryManager()  # v10

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]
        env   = self.env_ma[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        env_tag, _ = _market_env(price, env, self.env_ma[-1])

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            if self._em.tick_cooldown():
                return
            # v11: 涨跌停过滤
            if _is_limit_up(price, self.data.high[0]):
                return
            if _is_limit_down(price, self.data.low[0]):
                return
            # v11: 隔夜跳空过滤
            if _overnight_gap_risk(self.data.open[0], self.data.close[-1]) > 0.03:
                return
            if (self.crossover > 0
                    and self.macd_line[0] > 0
                    and price > trend
                    and env_tag != "bear"):
                pos_size = _atr_position_size(price, atr_val,
                                              open_price=self.data.open[0],
                                              prev_close=self.data.close[-1])
                self.order_target_percent(target=pos_size)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} MACD:{self.macd_line[0]:.2f} 仓位:{pos_size:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v11: 使用增强ATR
            eff_atr = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * eff_atr
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if env_tag == "bear":
                self._em.set_cooldown("熊市清仓", atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
            elif (self.crossover < 0 or price < trend * 0.97
                    or price < stop_line or self.hold_days > self.p.max_hold_days):
                reason = "死叉" if self.crossover < 0 else ("止损" if price < stop_line else f"超期{self.hold_days}天")
                self._em.set_cooldown(reason, atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略4：布林带策略 v5
# ============================================================
class BollingerStrategy(bt.Strategy):
    """
    布林带突破策略 v14
    v13→v14 P0级改进（反转类策略增加确认条件）：
      1. ADX趋势过滤：ADX<15时禁用（弱趋势/震荡市中触下轨不代表反转）
      2. 量能确认：成交量>20日均量的80%
      3. 硬止损收紧：ATR 1.5x→1.3x（截断接刀亏损更快）
    """
    params = (
        ("period",         20),
        ("devfactor",     2.0),
        ("rsi_period",     14),
        ("rsi_threshold",  40),
        ("adx_period",     14),      # v14: ADX趋势强度
        ("adx_min",        15),      # v14: ADX最低阈值
        ("vol_period",     20),      # v14: 成交量均线
        ("vol_min_ratio",  0.80),    # v14: 量比最低要求
        ("atr_period",     14),
        ("atr_stop_mult", 1.3),      # v14: 1.5→1.3
        ("trail_pct",    0.06),
        ("max_hold_days",  45),
        ("printlog",    False),
    )

    def __init__(self):
        self.boll = bt.indicators.BollingerBands(
            self.data.close, period=self.p.period, devfactor=self.p.devfactor
        )
        self.rsi      = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.adx      = bt.indicators.AverageDirectionalMovementIndex(
            self.data, period=self.p.adx_period)
        self.vol_ma   = bt.indicators.SMA(self.data.volume, period=self.p.vol_period)
        self.atr      = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None
        self._em = _EntryManager()  # v10

    def next(self):
        price = self.data.close[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        adx_val = self.adx[0] or 0
        vol_ratio = self.data.volume[0] / self.vol_ma[0] if self.vol_ma[0] > 0 else 0

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            if self._em.tick_cooldown():
                return
            # v11: 涨跌停过滤
            if _is_limit_up(price, self.data.high[0]):
                return
            if _is_limit_down(price, self.data.low[0]):
                return
            # v11: 隔夜跳空过滤
            if _overnight_gap_risk(self.data.open[0], self.data.close[-1]) > 0.03:
                return
            # v14: ADX趋势过滤
            if adx_val < self.p.adx_min:
                return
            # v14: 量能确认
            if vol_ratio < self.p.vol_min_ratio:
                return
            rsi_oversold  = self.rsi[0] < self.p.rsi_threshold
            rsi_turning   = self.rsi[0] > self.rsi[-1]
            if price < self.boll.lines.bot[0] and rsi_oversold and rsi_turning:
                pos_size = _atr_position_size(price, atr_val,
                                              open_price=self.data.open[0],
                                              prev_close=self.data.close[-1])
                self.order_target_percent(target=pos_size)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} p:{price:.2f} RSI:{self.rsi[0]:.1f} ADX:{adx_val:.1f} 量比:{vol_ratio:.2f} 仓位:{pos_size:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v11: 使用增强ATR
            eff_atr = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            dyn_mult = _dynamic_atr_stop_reversal(self.p.atr_stop_mult, atr_pct)
            stop = (self.entry_price or price) - dyn_mult * eff_atr
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line = max(stop, trail_stop)

            if price > self.boll.lines.top[0] or price < stop_line or self.hold_days > self.p.max_hold_days:
                reason = "止盈" if price > self.boll.lines.top[0] else ("止损" if price < stop_line else f"超期{self.hold_days}天")
                self._em.set_cooldown(reason, atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略5：动量策略 v5
# ============================================================
class MomentumStrategy(bt.Strategy):
    """
    动量策略 v14
    v13→v14 P0级改进（基于创业板诊断：动量两极分化，宁德+428% vs 东财-62%）：
      1. 涨幅过大过滤：20日涨幅>50%时放弃入场（防高位追涨被A杀）
      2. 波动率上限：ATR%>6%时放弃入场（极端波动市场风险过大）
    继承v5-v13：最小持仓7天、EMA60趋势过滤、EMA200熊市空仓、ATR动态止损
    """
    params = (
        ("period",          15),
        ("threshold",      0.05),
        ("trend_period",    60),
        ("env_period",     200),
        ("min_hold_days",    7),
        ("max_rise_pct",    0.50),   # v14: 20日涨幅上限
        ("max_atr_pct",     0.06),   # v14: ATR%上限
        ("atr_period",      14),
        ("atr_stop",       1.5),
        ("trail_pct",      0.06),
        ("max_hold_days",   45),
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
        self._em = _EntryManager()  # v10

    def next(self):
        mom   = self.momentum[0]
        price = self.data.close[0]
        trend = self.trend_ma[0]
        env   = self.env_ma[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        env_tag, _ = _market_env(price, env, self.env_ma[-1])

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            if self._em.tick_cooldown():
                return
            # v11: 涨跌停过滤
            if _is_limit_up(price, self.data.high[0]):
                return
            if _is_limit_down(price, self.data.low[0]):
                return
            # v11: 隔夜跳空过滤
            if _overnight_gap_risk(self.data.open[0], self.data.close[-1]) > 0.03:
                return
            # v14: 涨幅过大过滤（20日涨幅>50%放弃，防高位追涨被A杀）
            if mom > self.p.max_rise_pct:
                return
            # v14: 极端波动过滤（ATR%>6%放弃）
            if atr_pct > self.p.max_atr_pct:
                return
            if (mom > self.p.threshold
                    and price > trend
                    and env_tag != "bear"):
                # v10.2: 动量策略豁免冷却期（已通过验证），
                # 使用ATR动态仓位但min_pct=0.80（适度降仓保风控）
                pos_size = _atr_position_size(price, atr_val, min_pct=0.80,
                                              open_price=self.data.open[0],
                                              prev_close=self.data.close[-1])
                self.order_target_percent(target=pos_size)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 动量:{mom*100:.2f}% ATR%:{atr_pct:.2%} 仓位:{pos_size:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v11: 使用增强ATR
            eff_atr = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * eff_atr
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if env_tag == "bear":
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
            elif (self.hold_days >= self.p.min_hold_days
                    and (mom < 0 or price < stop_line or self.hold_days > self.p.max_hold_days)):
                # v10.2: 动量策略不设冷却期（已有min_hold 7天保护）
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略6：布林带 + RSI 组合策略 v5
# ============================================================
class BollingerRSIStrategy(bt.Strategy):
    """
    布林带 + RSI 双重确认策略 v14
    v13→v14 P0级改进（反转类策略增加确认条件）：
      1. ADX趋势过滤：ADX<15时禁用
      2. 量能确认：成交量>20日均量的80%
      3. 硬止损收紧：ATR 1.5x→1.3x
    """
    params = (
        ("bb_period",    20),
        ("bb_dev",      2.0),
        ("rsi_period",   14),
        ("rsi_buy",      35),
        ("rsi_sell",     65),
        ("adx_period",   14),      # v14: ADX趋势强度
        ("adx_min",      15),      # v14: ADX最低阈值
        ("vol_period",   20),      # v14: 成交量均线
        ("vol_min_ratio",0.80),    # v14: 量比最低要求
        ("atr_period",   14),
        ("atr_stop",    1.3),      # v14: 1.5→1.3
        ("trail_pct",   0.06),
        ("max_hold_days", 45),
        ("printlog",  False),
    )

    def __init__(self):
        self.boll = bt.indicators.BollingerBands(
            self.data.close, period=self.p.bb_period, devfactor=self.p.bb_dev
        )
        self.rsi  = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.adx  = bt.indicators.AverageDirectionalMovementIndex(
            self.data, period=self.p.adx_period)
        self.vol_ma = bt.indicators.SMA(self.data.volume, period=self.p.vol_period)
        self.atr  = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price = None
        self.hold_days = 0
        self.highest_held = None
        self._em = _EntryManager()  # v10

    def next(self):
        price = self.data.close[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        adx_val = self.adx[0] or 0
        vol_ratio = self.data.volume[0] / self.vol_ma[0] if self.vol_ma[0] > 0 else 0

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            if self._em.tick_cooldown():
                return
            # v11: 涨跌停过滤
            if _is_limit_up(price, self.data.high[0]):
                return
            if _is_limit_down(price, self.data.low[0]):
                return
            # v11: 隔夜跳空过滤
            if _overnight_gap_risk(self.data.open[0], self.data.close[-1]) > 0.03:
                return
            # v14: ADX趋势过滤
            if adx_val < self.p.adx_min:
                return
            # v14: 量能确认
            if vol_ratio < self.p.vol_min_ratio:
                return
            if price < self.boll.lines.bot[0] and self.rsi[0] < self.p.rsi_buy:
                pos_size = _atr_position_size(price, atr_val,
                                              open_price=self.data.open[0],
                                              prev_close=self.data.close[-1])
                self.order_target_percent(target=pos_size)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} price:{price:.2f} RSI:{self.rsi[0]:.1f} ADX:{adx_val:.1f} 量比:{vol_ratio:.2f} 仓位:{pos_size:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v11: 使用增强ATR
            eff_atr = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            dyn_mult = _dynamic_atr_stop_reversal(self.p.atr_stop, atr_pct)
            stop = (self.entry_price or price) - dyn_mult * eff_atr
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line = max(stop, trail_stop)

            if (price > self.boll.lines.top[0] or self.rsi[0] > self.p.rsi_sell
                    or price < stop_line or self.hold_days > self.p.max_hold_days):
                reason = "止盈" if (price > self.boll.lines.top[0] or self.rsi[0] > self.p.rsi_sell) else ("止损" if price < stop_line else f"超期{self.hold_days}天")
                self._em.set_cooldown(reason, atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略7：ATR 海龟策略 v5
# ============================================================
class ATRTurtleStrategy(bt.Strategy):
    """
    海龟式 ATR 趋势跟踪策略 v5
    v4c已实现改进：阳线确认、EMA60趋势过滤、追踪止损
    v5微调：追踪止损6%→8%（让利润更充分奔跑）
    """
    params = (
        ("entry_period",  20),
        ("exit_period",   10),
        ("atr_period",    14),
        ("atr_mult",     2.0),
        ("trend_period",  60),
        ("env_period",   200),
        ("trail_pct",    0.08),       # v5: 6%→8%，让利润充分奔跑
        ("max_hold_days", 45),       # v5: 30→45天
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
        self._em = _EntryManager()  # v10

    def next(self):
        price = self.data.close[0]
        trend = self.trend_ma[0]
        env   = self.env_ma[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        env_tag, _ = _market_env(price, env, self.env_ma[-1])

        if not self.position:
            self.highest_held = None
            self.hold_days = 0
            if self._em.tick_cooldown():
                return
            # v11: 涨跌停过滤（海龟突破极容易在涨停时触发）
            if _is_limit_up(price, self.data.high[0]):
                return
            if _is_limit_down(price, self.data.low[0]):
                return
            # v11: 隔夜跳空过滤
            if _overnight_gap_risk(self.data.open[0], self.data.close[-1]) > 0.03:
                return
            is_breakout    = price >= self.highest[-1]
            is_bull_candle = self.data.close[0] >= self.data.open[0]
            is_uptrend     = price > trend
            if is_breakout and is_bull_candle and is_uptrend and env_tag != "bear":
                pos_size = _atr_position_size(price, atr_val,
                                              open_price=self.data.open[0],
                                              prev_close=self.data.close[-1])
                self.order_target_percent(target=pos_size)
                self.entry_price  = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[买入] {self.data.datetime.date()} 突破:{price:.2f} 仓位:{pos_size:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v11: 使用增强ATR
            eff_atr = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            dyn_mult = _dynamic_atr_stop(self.p.atr_mult, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * eff_atr
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if env_tag == "bear":
                self._em.set_cooldown("熊市清仓", atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price  = None
                self.highest_held = None
            elif price < stop_line or price < self.lowest[-1] or self.hold_days > self.p.max_hold_days:
                reason = "止损" if price < stop_line else ("跌破N日低" if price < self.lowest[-1] else f"超期{self.hold_days}天")
                self._em.set_cooldown(reason, atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price  = None
                self.highest_held = None


# ============================================================
# 策略7b：趋势回调入场策略 v7（新增）
# ============================================================
class PullbackStrategy(bt.Strategy):
    """
    趋势回调入场策略 v7
    核心思路：EMA20/60多头排列中，价格回调到EMA20附近企稳即可入场。

    与双均线/海龟的区别：
      - 双均线：需要金叉事件（快线上穿慢线），在趋势中段可能已经错过
      - 海龟：需要突破N日新高，在回调时无法入场
      - 回调策略：只要有均线多头排列 + 回调到支撑位 = 入场（趋势中途上车）

    入场条件：
      1. 多头排列：EMA20 > EMA60 > EMA200
      2. 回调到位：价格从高点回落3~12%且接近EMA20（±3%范围）
      3. 企稳确认：当日收阳线（close >= open）
      4. 非熊市环境
      5. ADX>20：有明确趋势（防横盘假多头排列）

    退出条件：
      - 价格再次跌破EMA60*0.97（趋势反转）
      - 硬止损-10%
      - ATR动态止损
      - 追踪止损8%（回调策略趋势较明确，放宽止损让利润奔跑）
      - 最大持仓45天
    """
    params = (
        ("ema20_period",    20),
        ("ema60_period",    60),
        ("ema200_period",  200),
        ("adx_period",      14),
        ("adx_threshold",   20),          # ADX>20确认趋势强度
        ("atr_period",      14),
        ("atr_stop",       2.0),
        ("trail_pct",     0.08),          # 8%追踪止损
        ("hard_stop",      0.10),          # 硬止损-10%
        ("max_pullback",   0.12),          # 最大回调幅度12%
        ("max_hold_days",   45),           # 最大持仓45天
        ("printlog",      False),
    )

    def __init__(self):
        self.ema20  = bt.indicators.EMA(self.data.close, period=self.p.ema20_period)
        self.ema60  = bt.indicators.EMA(self.data.close, period=self.p.ema60_period)
        self.ema200 = bt.indicators.EMA(self.data.close, period=self.p.ema200_period)
        self.adx    = bt.indicators.AverageDirectionalMovementIndex(
            self.data, period=self.p.adx_period)
        self.atr    = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.entry_price  = None
        self.highest_held = None
        self.hold_days    = 0
        self._em = _EntryManager()  # v10

    def next(self):
        price = self.data.close[0]
        atr_val = self.atr[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0

        # 多头排列检测
        is_aligned = self.ema20[0] > self.ema60[0] > self.ema200[0]
        # 非熊市
        env_tag, _ = _market_env(price, self.ema200[0], self.ema200[-1])

        if not self.position:
            self.hold_days = 0
            self.highest_held = None
            if self._em.tick_cooldown():
                return

            if not is_aligned or env_tag == "bear":
                return

            if self.adx[0] < self.p.adx_threshold:
                return

            # v11: 涨跌停过滤
            if _is_limit_up(price, self.data.high[0]):
                return
            if _is_limit_down(price, self.data.low[0]):
                return
            # v11: 隔夜跳空过滤
            if _overnight_gap_risk(self.data.open[0], self.data.close[-1]) > 0.03:
                return

            recent_high = self.data.high.get(size=20)
            if recent_high is None or len(recent_high) < 20:
                return
            highest_20d = max(recent_high)
            pullback_pct = (highest_20d - price) / highest_20d if highest_20d > 0 else 0

            ema20_dist = abs(price - self.ema20[0]) / self.ema20[0] if self.ema20[0] > 0 else 1
            is_pullback = (0.03 <= pullback_pct <= self.p.max_pullback
                           and ema20_dist <= 0.03)

            is_bull_candle = price >= self.data.open[0]

            if is_pullback and is_bull_candle:
                pos_size = _atr_position_size(price, atr_val,
                                              open_price=self.data.open[0],
                                              prev_close=self.data.close[-1])
                self.order_target_percent(target=pos_size)
                self.entry_price = price
                self.highest_held = price
                if self.p.printlog:
                    print(f"[回调买入] {self.data.datetime.date()} "
                          f"价格:{price:.2f} EMA20:{self.ema20[0]:.2f} "
                          f"回调:{pullback_pct*100:.1f}% 仓位:{pos_size:.0%}")
        else:
            self.hold_days += 1
            if price > (self.highest_held or 0):
                self.highest_held = price

            # v11: 使用增强ATR
            eff_atr = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            dyn_mult = _dynamic_atr_stop(self.p.atr_stop, atr_pct)
            atr_stop   = (self.entry_price or price) - dyn_mult * eff_atr
            trail_stop = (self.highest_held or price) * (1 - self.p.trail_pct)
            stop_line  = max(atr_stop, trail_stop)

            if env_tag == "bear":
                self._em.set_cooldown("熊市清仓", atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
            elif (self.entry_price and price < self.entry_price * (1 - self.p.hard_stop)):
                self._em.set_cooldown("硬止损", atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
            elif price < self.ema60[0] * 0.97:
                self._em.set_cooldown("趋势反转", atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None
            elif price < stop_line or self.hold_days > self.p.max_hold_days:
                reason = "止损" if price < stop_line else f"超期{self.hold_days}天"
                self._em.set_cooldown(reason, atr_pct)
                self.order_target_percent(target=0.0)
                self.entry_price = None
                self.highest_held = None


# ============================================================
# 策略8：组合策略 v6.2（评分精选 + 趋势强度 + 移动止盈止损）
# ============================================================
class CombinedStrategy(bt.Strategy):
    """
    全策略组合 v6.2 → v11
    
    v6.2 核心设计理念（基于 v6.1 诊断数据）：
      - v6.1 问题：63笔交易中50笔中期交易(6-20天)全亏，利润全部来自11笔长期交易
      - 根因：状态信号（非事件信号）导致频繁入场，短期噪音被放大

    v6.2 改进：
      1. 评分体系：7个子策略按权重打分(0-100)，分数越高置信度越高
      2. 分级入场：
         - 高分(>=50): 90%仓位，无需等待（强信号立即入场）
         - 中分(>=30): 70%仓位，需趋势确认（price>EMA60）
         - 低分(<30):  不入场（信号质量不足，观望）
      3. 事件检测：只用 CrossOver(金叉) 事件入场，不用状态信号
      4. 趋势强度确认：EMA20 > EMA60 > EMA200 多头排列时加分
      5. 更长持仓：最大持仓60天，前15天只允许硬止损（破-12%才止损）
      6. 移动止盈止损：
         - 盈利>5%: 追踪止损收紧到4%（保护利润）
         - 盈利>10%: 追踪止损收紧到3%（强保护）
         - 盈利>15%: 追踪止损收紧到2%（利润锁定）
         - 亏损>-8%: ATR硬止损（截断亏损）
      7. 熊市保护：EMA200下方（价格<EMA200*0.95）立即清仓

    v11 改进：
      1. 涨跌停过滤：涨停不追涨，跌停不买入
      2. 隔夜跳空过滤：跳空>3%放弃入场
      3. 动量事件驱动：从状态信号(ROC>5%)改为突破瞬间(_mom[-1]<=threshold < _mom[0]>threshold)
      4. 指数硬过滤：EMA200下方禁止趋势策略单独入场；熊市(weak_bear/strong_bear)禁止纯趋势入场
    """
    params = (
        ("regime_file", ""),            # 市场状态 CSV 路径
        ("max_total_pct", 0.95),        # 总仓位上限
        ("base_pct", 0.90),             # 基础仓位
        ("cooldown_days", 10),          # 卖出后冷却期10天（避免频繁进出）
        ("hard_stop_pct", 0.12),        # 硬止损：亏损12%无条件止损
        ("safe_period", 15),            # 安全期：前15天只允许硬止损
        ("max_hold_days", 60),          # 最大持仓60天
        ("max_consec_losses", 2),       # v6.2b: 连续亏损N次后暂停交易
        ("pause_after_losses", 20),     # v6.2b: 连亏后暂停N天
        # 以下为各子策略的参数（复用现有 STRATEGIES 默认值）
        # 趋势策略
        ("dma_fast",       10),
        ("dma_slow",       30),
        ("dma_adx",        14),
        ("dma_adx_thr",    20),
        ("dma_trend",      60),
        ("dma_env",        200),
        ("dma_atr",        14),
        ("dma_atr_stop",   2.0),
        ("dma_trail",      0.06),
        ("dma_max_hold",   45),
        # MACD
        ("macd_fast",      12),
        ("macd_slow",      26),
        ("macd_signal",     9),
        ("macd_trend",     60),
        ("macd_env",      200),
        ("macd_atr",       14),
        ("macd_atr_stop",  1.5),
        ("macd_trail",     0.06),
        ("macd_max_hold",  45),
        # 动量
        ("mom_period",     15),
        ("mom_threshold",  0.05),
        ("mom_trend",      60),
        ("mom_env",       200),
        ("mom_min_hold",    7),
        ("mom_atr",        14),
        ("mom_atr_stop",   1.5),
        ("mom_trail",      0.06),
        ("mom_max_hold",   45),
        # 海龟
        ("turtle_entry",   20),
        ("turtle_exit",    10),
        ("turtle_atr",     14),
        ("turtle_atr_mult",2.0),
        ("turtle_trend",   60),
        ("turtle_env",    200),
        ("turtle_trail",   0.08),
        ("turtle_max_hold",45),
        # RSI
        ("rsi_period",     14),
        ("rsi_oversold",    35),
        ("rsi_overbought",  65),
        ("rsi_trend",      60),
        ("rsi_atr",        14),
        ("rsi_atr_stop",   2.0),
        ("rsi_trail",      0.06),
        ("rsi_max_hold",   45),
        # 布林带
        ("bb_period",      20),
        ("bb_dev",        2.0),
        ("bb_rsi_period",  14),
        ("bb_rsi_thr",     40),
        ("bb_atr",         14),
        ("bb_atr_stop",    1.5),
        ("bb_trail",       0.06),
        ("bb_max_hold",    45),
        # 布林+RSI
        ("br_bb_period",   20),
        ("br_bb_dev",     2.0),
        ("br_rsi_period",  14),
        ("br_rsi_buy",      35),
        ("br_rsi_sell",     65),
        ("br_atr",         14),
        ("br_atr_stop",    1.5),
        ("br_trail",       0.06),
        ("br_max_hold",    45),
        ("printlog",      False),
    )

    def __init__(self):
        # ---- 加载市场状态 ----
        self._regime_map = {}  # {date_str: (state, weights_dict)}
        if self.p.regime_file:
            try:
                import csv
                with open(self.p.regime_file, "r") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        d = str(row["trade_date"]).replace("-", "")
                        w = {}
                        for k in ["dual_ma", "macd", "momentum", "atr_turtle",
                                   "pullback", "rsi", "bollinger", "boll_rsi"]:
                            wk = f"w_{k}"
                            if wk in row:
                                w[k] = float(row[wk])
                        self._regime_map[d] = (row.get("state", "neutral"), w)
            except Exception as e:
                if self.p.printlog:
                    print(f"[CombinedStrategy] 加载市场状态失败: {e}")

        # ---- 通用指标（共享） ----
        self.ema200 = bt.indicators.EMA(self.data.close, period=200)
        self.ema60  = bt.indicators.EMA(self.data.close, period=60)
        self.ema20  = bt.indicators.EMA(self.data.close, period=20)  # v6.2: 多头排列
        self.atr14  = bt.indicators.ATR(self.data, period=14)
        # v14: 反转策略过滤指标
        self._adx14    = bt.indicators.AverageDirectionalMovementIndex(self.data, period=14)
        self._vol_ma20 = bt.indicators.SMA(self.data.volume, period=20)

        # ---- 子策略1：双均线 ----
        self._dma_fast   = bt.indicators.EMA(self.data.close, period=self.p.dma_fast)
        self._dma_slow   = bt.indicators.EMA(self.data.close, period=self.p.dma_slow)
        self._dma_cross  = bt.indicators.CrossOver(self._dma_fast, self._dma_slow)
        self._dma_adx    = bt.indicators.AverageDirectionalMovementIndex(
            self.data, period=self.p.dma_adx)

        # ---- 子策略2：MACD ----
        macd = bt.indicators.MACD(self.data.close,
            period_me1=self.p.macd_fast, period_me2=self.p.macd_slow,
            period_signal=self.p.macd_signal)
        self._macd_line   = macd.macd
        self._macd_signal = macd.signal
        self._macd_cross  = bt.indicators.CrossOver(self._macd_line, self._macd_signal)

        # ---- 子策略3：动量 ----
        self._mom = bt.indicators.ROC(self.data.close, period=self.p.mom_period)

        # ---- 子策略4：海龟 ----
        self._turtle_high  = bt.indicators.Highest(self.data.high, period=self.p.turtle_entry)
        self._turtle_low   = bt.indicators.Lowest(self.data.low, period=self.p.turtle_exit)

        # ---- 子策略5：RSI ----
        self._rsi = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)

        # ---- 子策略6：布林带 ----
        self._boll = bt.indicators.BollingerBands(
            self.data.close, period=self.p.bb_period, devfactor=self.p.bb_dev)
        self._bb_rsi = bt.indicators.RSI(self.data.close, period=self.p.bb_rsi_period)

        # ---- 子策略7：布林+RSI ----
        self._br_boll = bt.indicators.BollingerBands(
            self.data.close, period=self.p.br_bb_period, devfactor=self.p.br_bb_dev)
        self._br_rsi = bt.indicators.RSI(self.data.close, period=self.p.br_rsi_period)

        # ---- 交易状态 ----
        self._entry_price  = None
        self._highest_held = None
        self._hold_days    = 0
        self._cooldown     = 0
        self._consec_losses = 0         # v6.2b: 连续亏损计数
        self._pause_days   = 0          # v6.2b: 连亏暂停剩余天数

        # v8 baseline: 入场信息记录
        self._last_entry_info = None

        # v6.2: 策略权重（评分体系）
        self._signal_weights = {
            # 趋势策略 — 在趋势市中权重高
            "dual_ma":    15,
            "macd":       12,
            "momentum":   10,
            "atr_turtle": 13,
            # 反转策略 — 在振荡/熊市中权重高
            "rsi":        15,
            "bollinger":  15,
            "boll_rsi":   20,
        }

        # v7: 回调入场策略权重（趋势专用，独立于基础权重）
        self._pullback_weight = 15

        # v6.2: 策略分类
        self._trend_keys    = {"dual_ma", "macd", "momentum", "atr_turtle", "pullback"}
        self._reversal_keys = {"rsi", "bollinger", "boll_rsi"}

        # v6.2: 金叉事件缓存（只记录上一次 CrossOver 状态）
        self._prev_cross = {
            "dma": 0, "macd": 0,  # 0=无, 1=金叉中, -1=死叉中
        }
        self._hold_since_cross = {
            "dma": 0, "macd": 0,  # 金叉后天数计数
        }

    def _get_regime(self):
        """获取当前日期的市场状态和策略权重"""
        d = self.data.datetime.date(0).strftime("%Y%m%d")
        if d in self._regime_map:
            return self._regime_map[d]
        return "neutral", {}

    def _is_bull_alignment(self):
        """v6.2: 多头排列检测 — EMA20 > EMA60 > EMA200"""
        return self.ema20[0] > self.ema60[0] > self.ema200[0]

    def _cooldown_for_state(self, state: str) -> int:
        """v7: 根据市场状态动态调整冷却期
        牛市中快速重新入场（5天），熊市中更长时间冷却（15天）
        """
        _cooldown_map = {
            "strong_bull": 5,
            "weak_bull":   7,
            "neutral":    10,
            "weak_bear":  13,
            "strong_bear": 15,
        }
        return _cooldown_map.get(state, self.p.cooldown_days)

    def _compute_score(self):
        """
        v6.2: 评分体系
        计算当前市场状态的综合得分(0-100)和触发事件列表。

        评分规则：
          - 每个激活的子策略贡献其权重分
          - 趋势确认(多头排列)额外加15分
          - 熊市环境下反转策略加10分

        事件触发：
          - 趋势策略：仅当 CrossOver 刚发生金叉（事件驱动）
          - 反转策略：仅当信号首次出现（事件驱动）
        """
        price = self.data.close[0]
        trend = self.ema60[0]
        env   = self.ema200[0]
        env_tag, _ = _market_env(price, env, self.ema200[-1])

        # v7: 根据市场状态动态调整趋势策略评分权重
        state, _ = self._get_regime()
        if state in ("strong_bull", "weak_bull"):
            # 牛市中加大趋势策略评分：momentum 10→20, atr_turtle 13→25, pullback 15→25
            dynamic_weights = dict(self._signal_weights)
            dynamic_weights["momentum"] = 20
            dynamic_weights["atr_turtle"] = 25
            dynamic_weights["pullback"] = 25
        else:
            dynamic_weights = self._signal_weights

        score = 0
        triggered_events = []  # 触发的事件列表
        event_scores = {}       # v8: 每个事件的独立得分（用于同类取max）

        # ====== 趋势策略（事件驱动：金叉） ======

        # 1. 双均线：金叉事件 + ADX>20 + 非熊市
        dma_cross_val = self._dma_cross[0]
        dma_triggered = (dma_cross_val > 0 and self._prev_cross["dma"] <= 0)
        if dma_triggered and self._dma_adx[0] > self.p.dma_adx_thr and env_tag != "bear":
            event_scores["dual_ma"] = dynamic_weights["dual_ma"]
            triggered_events.append("dual_ma")
        if dma_cross_val > 0:
            self._prev_cross["dma"] = 1
        elif dma_cross_val < 0:
            self._prev_cross["dma"] = -1

        # 2. MACD：金叉事件 + MACD>0 + 非熊市
        macd_cross_val = self._macd_cross[0]
        macd_triggered = (macd_cross_val > 0 and self._prev_cross["macd"] <= 0)
        # v6.2f: MACD金叉后3天窗口期仍可入场（MACD是最稳定的趋势信号）
        macd_in_window = (macd_cross_val > 0 and self._prev_cross["macd"] == 1
                          and self._hold_since_cross.get("macd", 0) <= 3)
        macd_active = macd_triggered or macd_in_window
        if macd_active and self._macd_line[0] > 0 and price > trend and env_tag != "bear":
            pts = dynamic_weights["macd"] if macd_triggered else (dynamic_weights["macd"] - 2)
            event_scores["macd"] = pts
            triggered_events.append("macd")
        if macd_cross_val > 0:
            self._prev_cross["macd"] = 1
            self._hold_since_cross["macd"] = self._hold_since_cross.get("macd", 0) + 1
        elif macd_cross_val < 0:
            self._prev_cross["macd"] = -1
            self._hold_since_cross["macd"] = 0

        # 3. 动量：ROC突破阈值瞬间（v11: 事件驱动替代状态信号）
        # v14: 增加涨幅过大过滤+极端波动过滤
        atr_val_score = self.atr14[0] or 0.0001
        atr_pct_score = atr_val_score / price if price > 0 else 0
        mom_triggered = (self._mom[0] > self.p.mom_threshold
                         and self._mom[0] <= 0.50      # v14: 20日涨幅>50%放弃
                         and atr_pct_score <= 0.06     # v14: ATR%>6%放弃
                         and self._mom[-1] <= self.p.mom_threshold
                         and price > trend
                         and env_tag != "bear")
        if mom_triggered:
            event_scores["momentum"] = dynamic_weights["momentum"]
            triggered_events.append("momentum")

        # 4. 海龟：突破事件（新高触发）
        turtle_triggered = (price >= self._turtle_high[-1]
                            and self.data.close[0] >= self.data.open[0]
                            and price > trend
                            and env_tag != "bear")
        if turtle_triggered:
            event_scores["atr_turtle"] = dynamic_weights["atr_turtle"]
            triggered_events.append("atr_turtle")

        # 4b. 回调入场（v7新增）：多头排列 + 回调到EMA20附近 + 收阳线
        pullback_triggered = False
        if is_aligned := (self.ema20[0] > self.ema60[0] > self.ema200[0]):
            recent_high = self.data.high.get(size=20)
            if recent_high is not None and len(recent_high) >= 20:
                highest_20d = max(recent_high)
                pullback_pct = (highest_20d - price) / highest_20d if highest_20d > 0 else 0
                ema20_dist = abs(price - self.ema20[0]) / self.ema20[0] if self.ema20[0] > 0 else 1
                if (0.03 <= pullback_pct <= 0.15
                        and ema20_dist <= 0.03
                        and price >= self.data.open[0]):
                    pullback_triggered = True
                    # 回调策略使用独立权重（牛市中用动态权重）
                    pb_w = dynamic_weights.get("pullback", self._pullback_weight)
                    event_scores["pullback"] = pb_w
                    triggered_events.append("pullback")

        # ====== 反转策略（事件驱动：首次触底） ======
        # v6.2c: 反转策略在有趋势信号时降权（防混合信号冲突）
        has_trend_signal = len(triggered_events) > 0  # 已有趋势事件
        reversal_weight_factor = 0.5 if has_trend_signal else 1.0  # 趋势信号存在时反转降权

        # v14: 反转策略公共过滤（ADX+量能），使用组合策略__init__中定义的指标
        adx_val = self._adx14[0] or 0
        vol_ratio = self.data.volume[0] / self._vol_ma20[0] if self._vol_ma20[0] > 0 else 0
        reversal_adx_ok = adx_val >= 15      # v14: ADX<15禁用反转
        reversal_vol_ok = vol_ratio >= 0.80  # v14: 量比<0.80禁用反转

        # 5. RSI：RSI<35 + RSI拐头 + 阳线确认 + 价格>EMA60*0.88
        # v8: 增加拐头和阳线确认，降低假信号率
        # v14: ADX+量能过滤
        rsi_triggered = (self._rsi[0] < self.p.rsi_oversold
                         and self._rsi[0] > self._rsi[-1]       # v8: RSI拐头回升
                         and self.data.close[0] >= self.data.open[0]  # v8: 阳线确认
                         and price > trend * 0.92               # v14: 0.88→0.92
                         and reversal_adx_ok                     # v14: ADX>=15
                         and reversal_vol_ok)                    # v14: 量比>=0.80
        if rsi_triggered:
            event_scores["rsi"] = int(dynamic_weights["rsi"] * reversal_weight_factor)
            triggered_events.append("rsi")

        # 6. 布林带：触下轨 + RSI<40 + RSI拐头 + 阳线确认
        # v8: 增加阳线确认
        # v14: ADX+量能过滤
        bb_triggered = (price < self._boll.lines.bot[0]
                        and self._bb_rsi[0] < self.p.bb_rsi_thr
                        and self._bb_rsi[0] > self._bb_rsi[-1]
                        and self.data.close[0] >= self.data.open[0]  # v8: 阳线
                        and reversal_adx_ok                         # v14
                        and reversal_vol_ok)                        # v14
        if bb_triggered:
            event_scores["bollinger"] = int(dynamic_weights["bollinger"] * reversal_weight_factor)
            triggered_events.append("bollinger")

        # 7. 布林+RSI：触下轨 + RSI<35 + RSI拐头 + 阳线确认
        # v8: 增加拐头和阳线确认（与 S2/S6 对齐）
        # v14: ADX+量能过滤
        br_triggered = (price < self._br_boll.lines.bot[0]
                        and self._br_rsi[0] < self.p.br_rsi_buy
                        and self._br_rsi[0] > self._br_rsi[-1]  # v8: RSI拐头
                        and self.data.close[0] >= self.data.open[0]  # v8: 阳线
                        and reversal_adx_ok                     # v14
                        and reversal_vol_ok)                    # v14
        if br_triggered:
            event_scores["boll_rsi"] = int(dynamic_weights["boll_rsi"] * reversal_weight_factor)
            triggered_events.append("boll_rsi")

        # ====== 趋势确认加分（不受同类取max影响） ======
        if self._is_bull_alignment():
            score += 15  # 多头排列加分
            # v7: 趋势持续性加分 — 价格连续N天在EMA20上方
            days_above_ema20 = 0
            for i in range(1, min(6, len(self.data))):
                if self.data.close[-i] > self.ema20[-i]:
                    days_above_ema20 += 1
                else:
                    break
            if days_above_ema20 >= 5:
                score += 10  # 连续5天以上在EMA20上方 = 强趋势持续
            elif days_above_ema20 >= 3:
                score += 5   # 连续3天以上 = 趋势稳定

        # v8 bugfix: 同类策略取 max，不叠加
        # 趋势类: dual_ma, macd, momentum, atr_turtle, pullback
        # 反转类: rsi, bollinger, boll_rsi
        for category in (self._trend_keys, self._reversal_keys):
            active_in_cat = [e for e in triggered_events if e in category]
            if len(active_in_cat) > 1:
                # 保留得分最高的策略，移除其他同类的分数
                best = max(active_in_cat, key=lambda e: event_scores.get(e, 0))
                for e in active_in_cat:
                    if e != best:
                        triggered_events.remove(e)
                        del event_scores[e]

        # 将最终保留的事件分数加总
        score += sum(event_scores.values())

        return score, triggered_events

    def _classify_entry(self, events):
        """
        v12: 根据入场事件列表分类入场类型。
        分类依据：
          - trend:    所有触发事件均为趋势类（dual_ma/macd/momentum/atr_turtle/pullback）
          - pullback: 触发事件包含 pullback（回调入场逻辑独立于趋势金叉/突破）
          - reversal: 所有触发事件均为反转类（rsi/bollinger/boll_rsi）
          - mixed:    同时有趋势类和反转类事件
        """
        if not events:
            return "mixed"
        has_trend = any(e in self._trend_keys and e != "pullback" for e in events)
        has_pullback = "pullback" in events
        has_reversal = any(e in self._reversal_keys for e in events)

        if has_pullback and not has_reversal:
            return "pullback"
        elif has_trend and has_pullback and has_reversal:
            return "mixed"
        elif has_trend and not has_reversal:
            return "trend"
        elif has_reversal and not has_trend:
            return "reversal"
        else:
            return "mixed"

    def _get_exit_params(self, entry_type):
        """
        v12: 根据入场类型返回差异化退出参数。

        | 入场类型 | 追踪止损 | 最大持仓 | 安全期 | 特殊退出条件 |
        |---------|---------|---------|-------|------------|
        | trend    | 10%/8%/6%/4% (宽) | 80天 | 15天 | 无（长持有） |
        | pullback | 8%/6%/4%/3%      | 50天 | 15天 | 盈利>10%快速止盈 |
        | reversal | 10%/8%/6%        | 35天 | 10天 | RSI>50均值回归止盈 |
        | mixed    | 8%/6%/4%/3%      | 60天 | 15天 | 无（默认折中） |
        """
        _params = {
            "trend": {
                # 趋势策略：比v11更宽的追踪+更长持有，让利润充分奔跑
                # v12.1: 安全期保持15天（20天太长会错过趋势中段入场）
                "trail_schedule": [(0.20, 0.04), (0.15, 0.05), (0.10, 0.07), (0.05, 0.08)],
                "max_hold": 80,
                "safe_period": 15,
                "hard_stop": 0.12,
                "atr_stop_base": 2.5,   # 更宽ATR止损（趋势容忍大回调）
                "mean_reversion": False,
                "quick_tp": None,
            },
            "pullback": {
                # 回调策略：快速止盈+中等持有
                # v12.1: 硬止损放宽到12%（与全局一致，宁德时代回调反弹大）
                "trail_schedule": [(0.15, 0.03), (0.10, 0.04), (0.05, 0.06)],
                "max_hold": 50,
                "safe_period": 15,
                "hard_stop": 0.12,
                "atr_stop_base": 2.0,
                "mean_reversion": False,
                "quick_tp": 0.10,        # 盈利>10%直接止盈（回调反弹通常幅度有限）
            },
            "reversal": {
                # 反转策略：均值回归+短持有+宽追踪（反弹需要空间）
                "trail_schedule": [(0.10, 0.06), (0.05, 0.08)],
                "max_hold": 35,
                "safe_period": 10,       # 反转效果立竿见影
                "hard_stop": 0.10,       # 反转硬止损更紧
                "atr_stop_base": 2.0,
                "mean_reversion": True,  # RSI>50 均值回归止盈
                "quick_tp": None,
            },
            "mixed": {
                # 混合信号：折中参数
                "trail_schedule": [(0.15, 0.03), (0.10, 0.04), (0.05, 0.06)],
                "max_hold": 60,
                "safe_period": 15,
                "hard_stop": 0.12,
                "atr_stop_base": 2.0,
                "mean_reversion": False,
                "quick_tp": None,
            },
        }
        return _params.get(entry_type, _params["mixed"])

    def _compute_exit(self):
        """
        v6.2 → v12: 退出逻辑 — 分策略多级止盈止损
        根据入场事件类型使用差异化退出参数，替代v11的统一模板。

        返回 (should_exit: bool, reason: str)
        """
        price = self.data.close[0]
        atr_val = self.atr14[0] or 0.0001
        atr_pct = atr_val / price if price > 0 else 0
        entry = self._entry_price or price

        # 当前盈亏比例
        pnl_pct = (price - entry) / entry if entry > 0 else 0

        # v12: 获取入场类型和对应退出参数
        entry_type = "mixed"
        if self._last_entry_info and "entry_type" in self._last_entry_info:
            entry_type = self._last_entry_info["entry_type"]
        ep = self._get_exit_params(entry_type)

        # 1. 熊市清仓（优先级最高，所有类型一致）
        env_tag, _ = _market_env(price, self.ema200[0], self.ema200[-1])
        if env_tag == "bear":
            return True, "熊市清仓"

        # 2. 超过最大持仓天数（按入场类型动态调整）
        if self._hold_days > ep["max_hold"]:
            return True, f"超期{self._hold_days}天"

        # 3. 硬止损（按入场类型调整阈值）
        if pnl_pct < -ep["hard_stop"]:
            return True, f"硬止损-{pnl_pct*100:.1f}%"

        # 4. 安全期内：允许硬止损、熊市清仓、极端波动止损
        #    v13新增：盈利>5%时允许追踪止损保护利润（防止快涨后回吐）
        if self._hold_days <= ep["safe_period"]:
            # v9: 极端波动止损 — 单日跌幅超过3倍ATR时允许止损（黑天鹅保护）
            daily_range = (self.data.high[0] - self.data.low[0]) / self.data.close[0]
            if daily_range > 3 * atr_pct:
                return True, f"极端波动止损(range:{daily_range*100:.1f}%>3×ATR{atr_pct*100:.1f}%)"
            # v13: 安全期利润保护 — 盈利>5%时允许从最高点回撤6%止盈（防回吐）
            if pnl_pct > 0.05:
                highest = self._highest_held or price
                trail_from_high = (price - highest) / highest if highest > 0 else 0
                if trail_from_high < -0.06:
                    return True, f"安全期止盈(pnl:{pnl_pct*100:.1f}%,回撤:{trail_from_high*100:.1f}%)"
            return False, ""

        # 5. v12: 快速止盈（仅 pullback 类型）
        if ep["quick_tp"] and pnl_pct >= ep["quick_tp"]:
            return True, f"回调止盈({pnl_pct*100:.1f}%)"

        # 6. v12: 均值回归止盈（仅 reversal 类型）
        if ep["mean_reversion"] and self._rsi[0] > 50:
            return True, f"均值回归止盈(RSI:{self._rsi[0]:.0f})"

        # 7. 盈利后的分级追踪止损（按入场类型的 trail_schedule）
        highest = self._highest_held or price
        trail_from_high = (price - highest) / highest if highest > 0 else 0

        for pnl_threshold, trail_pct in ep["trail_schedule"]:
            if pnl_pct > pnl_threshold:
                if trail_from_high < -trail_pct:
                    return True, f"止盈(pnl:{pnl_pct*100:.1f}%,trail:{trail_pct*100:.0f}%)"
                break  # 只匹配第一个满足的阈值

        # 8. ATR动态止损（盈利低于最低追踪阈值时使用）
        lowest_trail_trigger = ep["trail_schedule"][-1][0] if ep["trail_schedule"] else 0.05
        if pnl_pct <= lowest_trail_trigger:
            # v11: 使用增强ATR（含隔夜跳空）
            eff_atr = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            # v12: 按入场类型使用不同ATR乘数
            if entry_type == "reversal":
                dyn_mult = _dynamic_atr_stop_reversal(ep["atr_stop_base"], atr_pct)
            else:
                dyn_mult = _dynamic_atr_stop(ep["atr_stop_base"], atr_pct)
            atr_stop = entry - dyn_mult * eff_atr
            if price < atr_stop:
                return True, f"ATR止损"

        return False, ""

    def next(self):
        price = self.data.close[0]
        state, weights = self._get_regime()

        if not self.position:
            self._hold_days = 0
            self._highest_held = None

            # 冷却期递减
            if self._cooldown > 0:
                self._cooldown -= 1
                return

            # v6.2b: 连亏暂停递减
            if self._pause_days > 0:
                self._pause_days -= 1
                return

            # v6.2: 评分 + 事件检测
            score, events = self._compute_score()

            if not events:
                return  # 没有触发任何事件

            # v11: 涨跌停过滤
            if _is_limit_up(price, self.data.high[0]):
                return
            if _is_limit_down(price, self.data.low[0]):
                return
            # v11: 隔夜跳空过滤
            if _overnight_gap_risk(self.data.open[0], self.data.close[-1]) > 0.03:
                return

            # v6.2b: 反转策略在连续下跌趋势中禁用（防接飞刀）
            # 如果价格<EMA60且连续3天收阴线，反转策略信号无效
            reversal_events = [e for e in events if e in self._reversal_keys]
            trend_events = [e for e in events if e in self._trend_keys]
            if reversal_events and not trend_events:
                is_declining = (price < self.ema60[0]
                                and self.data.close[-1] < self.data.open[-1]
                                and self.data.close[-2] < self.data.open[-2])
                if is_declining:
                    # 连续下跌趋势中，反转信号不可靠，移除
                    events = trend_events
                    if not events:
                        return
                # v13: 动态反转门槛（替代固定≥2个硬性要求）
                # 震荡市(ADX<20)：1个反转信号+价格>EMA60趋势确认即可入场
                # 趋势市(ADX≥20)：仍需≥2个反转信号增强确定性
                adx_val = self._dma_adx[0] if hasattr(self, '_dma_adx') else 25
                if len(reversal_events) < 2:
                    if adx_val >= 20 or price <= self.ema60[0]:
                        return  # 趋势市中单反转不可靠，或价格在EMA60下方

            # v6.2: 分级入场
            # EMA200下方禁止趋势策略单独入场（趋势保护）
            env_tag, _ = _market_env(price, self.ema200[0], self.ema200[-1])

            if price < self.ema200[0] and trend_events and not reversal_events:
                return  # EMA200下方只有趋势信号 → 不入场

            # v11: 指数硬过滤（调优：仅强熊禁止纯趋势入场，弱熊提高门槛）
            # 强熊(weak_bear/strong_bear)中禁止纯趋势策略入场（指数决定一切）
            if state == "strong_bear" and trend_events and not reversal_events:
                return  # 强熊+纯趋势 → 禁止入场
            # 弱熊中趋势策略需要更高分数（>=45）才能入场
            if state == "weak_bear" and trend_events and not reversal_events and score < 45:
                return  # 弱熊+趋势信号+低分 → 不入场

            # v6.2e: 动态入场门槛
            # 趋势信号（金叉/突破）可靠性高，用低门槛；反转信号需要高门槛
            has_trend_event = any(e in self._trend_keys for e in events)
            has_reversal_only = all(e in self._reversal_keys for e in events)

            if has_trend_event:
                # 有趋势信号：较低门槛（趋势跟随已经验证过有效性）
                min_score = 30
            else:
                # 只有反转信号：高门槛（需要多策略共振确认）
                min_score = 40

            # v9: 三档仓位（50%/70%/90%）
            # v13: 三档仓位与ATR动态仓位取min（高波动自动降仓）
            if score >= 50:
                target_pct = self.p.base_pct  # 90%
            # 中分入场：70%仓位
            elif score >= 40:
                target_pct = 0.70
            # 低分入场：50%仓位，需价格>EMA60
            elif score >= min_score and price > self.ema60[0]:
                target_pct = 0.50
            # 低分: 不入场
            else:
                return

            # v13: ATR动态仓位调节 — 高波动时降低仓位
            atr_val = self.atr14[0] or 0.0001
            atr_max = _enhanced_atr(atr_val, self.data.open[0], self.data.close[-1], price)
            atr_pct_val = atr_max / price if price > 0 else 0
            if atr_pct_val > 0.04:
                atr_cap = 0.60   # 高波动上限60%
            elif atr_pct_val > 0.025:
                atr_cap = 0.75   # 中波动上限75%
            else:
                atr_cap = target_pct  # 低波动不限制
            target_pct = min(target_pct, atr_cap)

            self.order_target_percent(target=target_pct)
            self._entry_price = price
            self._highest_held = price
            # v8 baseline: 记录入场信息供 analyzer 收集
            # v12: 新增 entry_type 字段，用于分策略退出
            self._last_entry_info = {
                "score": score,
                "position": target_pct,
                "events": list(events),
                "has_trend": has_trend_event,
                "entry_type": self._classify_entry(events),
            }
            if self.p.printlog:
                print(f"[组合买入] {self.data.datetime.date()} "
                      f"分数:{score} 价格:{price:.2f} "
                      f"仓位:{target_pct:.0%} 事件:{sorted(events)}")
        else:
            self._hold_days += 1
            if price > (self._highest_held or 0):
                self._highest_held = price

            # v6.2: 退出检查
            should_exit, reason = self._compute_exit()
            if should_exit:
                pnl_pct = (price - (self._entry_price or price)) / (self._entry_price or price) * 100
                self.order_target_percent(target=0.0)
                self._entry_price = None
                self._highest_held = None
                # v8: 按退出原因动态调整冷却期
                base_cd = self._cooldown_for_state(state)
                if "止盈" in reason:
                    # 止盈退出：趋势可能延续，短冷却
                    self._cooldown = max(3, base_cd // 2)
                elif "硬止损" in reason or "熊市" in reason:
                    # 硬止损/熊市：趋势破坏，长冷却
                    self._cooldown = min(30, int(base_cd * 1.5))
                else:
                    # ATR止损/超期：标准冷却
                    self._cooldown = base_cd

                # v6.2b: 连亏检测
                if pnl_pct < 0:
                    self._consec_losses += 1
                    if self._consec_losses >= self.p.max_consec_losses:
                        self._pause_days = self.p.pause_after_losses
                        self._consec_losses = 0
                else:
                    self._consec_losses = 0

                # v8 bugfix → v13: 按退出原因决定是否重置金叉缓存
                # 趋势破坏性退出（熊市/硬止损/极端波动止损）→ 重置
                # 非趋势退出（止盈/ATR止损/超期）→ 保留方向，防误判
                trend_broken = ("熊市" in reason or "硬止损" in reason
                                or "极端波动" in reason)
                if trend_broken:
                    self._prev_cross = {"dma": 0, "macd": 0}
                    self._hold_since_cross = {"macd": 0}
                if self.p.printlog:
                    print(f"[组合卖出] {self.data.datetime.date()} "
                          f"价格:{price:.2f} 持仓:{self._hold_days}天 "
                          f"盈亏:{pnl_pct:+.1f}% 原因:{reason}")


# ============================================================
# 策略注册表
# ============================================================
STRATEGIES = {
    "dual_ma":    {
        "class":  DualMAStrategy,
        "name":   "双均线策略",
        "params": {"fast_period": 10, "slow_period": 30,
                   "adx_period": 14, "adx_threshold": 20,       # v5: 20
                   "trend_period": 60,                          # v5: EMA60
                   "env_period": 200, "atr_period": 14, "atr_stop": 2.0,
                   "trail_pct": 0.06, "max_hold_days": 45},
    },
    "rsi":        {
        "class":  RSIStrategy,
        "name":   "RSI超买超卖",
        "params": {"rsi_period": 14, "oversold": 35, "overbought": 65,
                   "trend_period": 60,
                   "atr_period": 14, "atr_stop": 2.0, "trail_pct": 0.06,
                   "max_hold_days": 45},
    },
    "macd":       {
        "class":  MACDStrategy,
        "name":   "MACD策略",
        "params": {"fast": 12, "slow": 26, "signal": 9, "trend_period": 60,
                   "env_period": 200, "atr_period": 14, "atr_stop": 1.5,
                   "trail_pct": 0.06, "max_hold_days": 45},
    },
    "bollinger":  {
        "class":  BollingerStrategy,
        "name":   "布林带策略",
        "params": {"period": 20, "devfactor": 2.0, "rsi_period": 14,
                   "rsi_threshold": 40,
                   "atr_period": 14, "atr_stop_mult": 1.5, "trail_pct": 0.06,
                   "max_hold_days": 45},
    },
    "momentum":   {
        "class":  MomentumStrategy,
        "name":   "动量策略",
        "params": {"period": 15, "threshold": 0.05, "trend_period": 60,
                   "env_period": 200, "min_hold_days": 7,       # v5: 7天
                   "atr_period": 14, "atr_stop": 1.5, "trail_pct": 0.06,
                   "max_hold_days": 45},
    },
    "boll_rsi":   {
        "class":  BollingerRSIStrategy,
        "name":   "布林带+RSI组合",
        "params": {"bb_period": 20, "bb_dev": 2.0, "rsi_period": 14,
                   "rsi_buy": 35, "rsi_sell": 65,
                   "atr_period": 14, "atr_stop": 1.5, "trail_pct": 0.06,
                   "max_hold_days": 45},
    },
    "atr_turtle": {
        "class":  ATRTurtleStrategy,
        "name":   "ATR海龟策略",
        "params": {"entry_period": 20, "exit_period": 10, "atr_period": 14,
                   "atr_mult": 2.0, "trend_period": 60, "env_period": 200,
                   "trail_pct": 0.08, "max_hold_days": 45},
    },
    # v7 新增：趋势回调入场策略
    "pullback": {
        "class":  PullbackStrategy,
        "name":   "回调入场策略",
        "params": {"ema20_period": 20, "ema60_period": 60, "ema200_period": 200,
                   "adx_period": 14, "adx_threshold": 20,
                   "atr_period": 14, "atr_stop": 2.0, "trail_pct": 0.08,
                   "hard_stop": 0.10, "max_pullback": 0.12, "max_hold_days": 45},
    },
    # v6 新增：组合策略
    "combined": {
        "class":  CombinedStrategy,
        "name":   "组合策略(动态权重)",
        "params": {
            # v6.2: 组合策略特有参数
            "max_total_pct": 0.95,
            "base_pct": 0.90,
            "cooldown_days": 10,        # v6.2: 冷却期10天
            "hard_stop_pct": 0.12,      # v6.2: 硬止损12%
            "safe_period": 15,          # v6.2: 安全期15天
            "max_hold_days": 60,        # v6.2: 最大持仓60天
            "max_consec_losses": 2,     # v6.2b: 连亏2次后暂停
            "pause_after_losses": 20,   # v6.2b: 暂停20天
            # 以下与各子策略对齐（默认值）
            "dma_fast": 10, "dma_slow": 30, "dma_adx": 14, "dma_adx_thr": 20,
            "dma_trend": 60, "dma_env": 200, "dma_atr": 14, "dma_atr_stop": 2.0,
            "dma_trail": 0.06, "dma_max_hold": 45,
            "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
            "macd_trend": 60, "macd_env": 200, "macd_atr": 14, "macd_atr_stop": 1.5,
            "macd_trail": 0.06, "macd_max_hold": 45,
            "mom_period": 15, "mom_threshold": 0.05,
            "mom_trend": 60, "mom_env": 200, "mom_min_hold": 7,
            "mom_atr": 14, "mom_atr_stop": 1.5,
            "mom_trail": 0.06, "mom_max_hold": 45,
            "turtle_entry": 20, "turtle_exit": 10, "turtle_atr": 14,
            "turtle_atr_mult": 2.0, "turtle_trend": 60, "turtle_env": 200,
            "turtle_trail": 0.08, "turtle_max_hold": 45,
            "rsi_period": 14, "rsi_oversold": 35, "rsi_overbought": 65,
            "rsi_trend": 60, "rsi_atr": 14, "rsi_atr_stop": 2.0,
            "rsi_trail": 0.06, "rsi_max_hold": 45,
            "bb_period": 20, "bb_dev": 2.0, "bb_rsi_period": 14, "bb_rsi_thr": 40,
            "bb_atr": 14, "bb_atr_stop": 1.5, "bb_trail": 0.06, "bb_max_hold": 45,
            "br_bb_period": 20, "br_bb_dev": 2.0, "br_rsi_period": 14,
            "br_rsi_buy": 35, "br_rsi_sell": 65,
            "br_atr": 14, "br_atr_stop": 1.5, "br_trail": 0.06, "br_max_hold": 45,
        },
        # 组合策略特殊标记：需要预加载 regime_file
        "needs_regime": True,
    },
}
