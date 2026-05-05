"""
市场状态检测模块 v6
多指标综合评分，判断市场牛熊状态，动态分配策略权重。

指标体系（A股全量5个，港股/美股仅前3个）：
  技术指标：EMA200位置(30%) + MACD零轴(20%) + ADX趋势强度(15%)
  宏观数据：PE分位数(20%) + 北向资金(15%)

评分映射：0-20 强熊、20-40 弱熊、40-60 中性、60-80 弱牛、80-100 强牛

使用方式：
  - 离线：generate_regime_csv(index_data, macro_data, output_path) → 预计算 CSV
  - 在线：MarketRegimeDetector.from_csv(csv_path) → 加载预计算结果
  - Backtrader 策略通过预加载 CSV 查表获取市场状态
"""
import pandas as pd
import numpy as np
from loguru import logger
from pathlib import Path

# 项目根目录
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
REGIME_CSV = DATA_DIR / "market_regime.csv"
MACRO_CSV = DATA_DIR / "market_macro.csv"

# ============================================================
# 市场状态定义
# ============================================================

STATE_NAMES = {
    "strong_bull": "强牛",
    "weak_bull": "弱牛",
    "neutral": "中性",
    "weak_bear": "弱熊",
    "strong_bear": "强熊",
}

STATE_COLORS = {
    "strong_bull": "#00d4aa",
    "weak_bull": "#7dcea0",
    "neutral": "#f0b90b",
    "weak_bear": "#e67e22",
    "strong_bear": "#e74c3c",
}

# A股全量指标权重
WEIGHTS_CN = {
    "ema200_position": 0.30,
    "macd_positive":   0.20,
    "adx_trend":       0.15,
    "pe_percentile":   0.20,
    "north_money":     0.15,
}

# 港股/美股（仅技术指标）
WEIGHTS_TECH = {
    "ema200_position": 0.40,
    "macd_positive":   0.30,
    "adx_trend":       0.30,
}

# ============================================================
# 策略权重分配表（按市场状态）
# ============================================================

# 策略键名（与 STRATEGIES 注册表一致）
STRATEGY_KEYS = ["dual_ma", "macd", "momentum", "atr_turtle", "pullback", "rsi", "bollinger", "boll_rsi"]

# 格式：{state: [dual_ma, macd, momentum, atr_turtle, pullback, rsi, bollinger, boll_rsi]}
STRATEGY_WEIGHTS = {
    "strong_bull": [0.18, 0.13, 0.17, 0.17, 0.15, 0.08, 0.06, 0.06],
    "weak_bull":   [0.14, 0.10, 0.12, 0.12, 0.10, 0.14, 0.14, 0.14],
    "neutral":     [0.07, 0.04, 0.04, 0.04, 0.03, 0.22, 0.28, 0.28],
    "weak_bear":   [0.04, 0.02, 0.02, 0.02, 0.01, 0.24, 0.32, 0.33],
    "strong_bear": [0.02, 0.01, 0.01, 0.01, 0.00, 0.27, 0.34, 0.34],
}


def get_strategy_weights(state: str) -> dict:
    """根据市场状态获取7个策略的权重分配"""
    weights = STRATEGY_WEIGHTS.get(state, STRATEGY_WEIGHTS["neutral"])
    return {k: v for k, v in zip(STRATEGY_KEYS, weights)}


def score_to_state(score: float) -> str:
    """评分 → 市场状态"""
    if score >= 80:
        return "strong_bull"
    elif score >= 60:
        return "weak_bull"
    elif score >= 40:
        return "neutral"
    elif score >= 20:
        return "weak_bear"
    else:
        return "strong_bear"


# ============================================================
# 技术指标计算（离线用 pandas，不依赖 backtrader）
# ============================================================

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _macd_line(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = _ema(series, fast)
    ema_slow = _ema(series, slow)
    macd_line = ema_fast - ema_slow
    return macd_line


def _adx_calc(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """简化 ADX 计算"""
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
# 指标评分函数（每个指标返回 0-100 分）
# ============================================================

def _score_ema200_position(price: float, ema200: float) -> float:
    """EMA200 位置评分：价格相对 EMA200 的偏离度"""
    if not ema200 or ema200 <= 0:
        return 50.0
    ratio = price / ema200
    # 放宽评分范围：
    # ratio 1.15+ → 95分, 1.05 → 65分, 1.00 → 50分, 0.95 → 35分, 0.85- → 5分
    if ratio >= 1.15:
        return 95
    elif ratio >= 1.05:
        return 55 + (ratio - 1.05) / 0.10 * 40
    elif ratio >= 0.95:
        return 30 + (ratio - 0.95) / 0.10 * 25
    elif ratio >= 0.85:
        return 5 + (ratio - 0.85) / 0.10 * 25
    else:
        return max(0, 5 - (0.85 - ratio) * 30)


def _score_macd_positive(macd_val: float, hist_val: float = 0) -> float:
    """MACD 零轴评分：MACD 线和柱状图的强度"""
    if macd_val is None or np.isnan(macd_val):
        return 50.0
    # 放宽评分：让小幅正值的得分更高
    if macd_val > 0 and hist_val > 0:
        score = 65 + min(35, abs(hist_val) * 2000)
    elif macd_val > 0:
        score = 55 + min(15, abs(macd_val) * 500)
    elif macd_val > -0.3:
        score = 40 + max(0, 15 + macd_val * 50)
    else:
        score = max(5, 25 + macd_val * 15)
    return max(0, min(100, score))


def _score_adx_trend(adx_val: float) -> float:
    """ADX 趋势强度评分"""
    if np.isnan(adx_val) or adx_val < 0:
        return 20.0  # 无趋势
    # ADX > 40 → 强趋势 90分, 25-40 → 趋势形成 60-80分, < 20 → 无趋势 20-40分
    if adx_val >= 40:
        return 90
    elif adx_val >= 25:
        return 50 + (adx_val - 25) / 15 * 40
    elif adx_val >= 15:
        return 30 + (adx_val - 15) / 10 * 20
    else:
        return 15 + adx_val


def _score_pe_percentile(pe_pct: float) -> float:
    """PE 分位数评分：低估值（低分位）→ 高分"""
    if np.isnan(pe_pct) or pe_pct is None:
        return 50.0
    # PE 分位数低 → 便宜 → 高分（牛市机会）
    # PE 分位数高 → 贵 → 低分（风险大）
    return max(0, min(100, 100 - pe_pct))


def _score_north_money(north_flow: float, ma20_flow: float) -> float:
    """北向资金评分：净流入 → 高分"""
    if north_flow is None or north_flow == "" or ma20_flow is None:
        return 50.0
    north_flow = float(north_flow)
    ma20_flow = float(ma20_flow)
    if ma20_flow == 0:
        return 50.0
    # 当日净流入相对20日均值的强度
    ratio = north_flow / ma20_flow if ma20_flow != 0 else 1
    if ratio > 2.0:
        return 90
    elif ratio > 1.0:
        return 60 + (ratio - 1.0) / 1.0 * 30
    elif ratio > 0.5:
        return 40 + (ratio - 0.5) / 0.5 * 20
    else:
        return max(0, 20 + ratio * 20)


# ============================================================
# 核心类：市场状态检测器
# ============================================================

class MarketRegimeDetector:
    """
    市场状态检测器
    
    使用方式1：离线预计算（推荐，用于回测）
        detector = MarketRegimeDetector(index_df, macro_df, market="cn")
        detector.generate()
        detector.to_csv("data/market_regime.csv")
    
    使用方式2：加载预计算结果（用于回测和实时信号）
        detector = MarketRegimeDetector.from_csv("data/market_regime.csv")
        regime = detector.get_regime("2025-03-28")
    """

    def __init__(self, index_df: pd.DataFrame = None, macro_df: pd.DataFrame = None,
                 market: str = "cn"):
        """
        参数:
            index_df: 指数日线数据（date, open, high, low, close, volume）
            macro_df: 宏观数据（date, pe_percentile_10y, north_money）
            market: 市场 "cn"|"hk"|"us"
        """
        self.market = market
        self.index_df = index_df
        self.macro_df = macro_df
        self.regime_df = None

    @classmethod
    def from_csv(cls, csv_path: str) -> "MarketRegimeDetector":
        """从预计算 CSV 加载"""
        detector = cls()
        try:
            detector.regime_df = pd.read_csv(csv_path)
            if "trade_date" in detector.regime_df.columns:
                # 确保 trade_date 是字符串格式 YYYYMMDD
                detector.regime_df["trade_date"] = detector.regime_df["trade_date"].astype(str).str.replace("-", "")
        except Exception as e:
            logger.warning(f"加载市场状态 CSV 失败: {e}")
            detector.regime_df = pd.DataFrame()
        return detector

    def generate(self) -> pd.DataFrame:
        """
        计算每日市场状态评分
        
        返回: DataFrame，列 = [trade_date, score, state, 
               ema200_score, macd_score, adx_score, pe_score, north_score,
               w_dual_ma, w_macd, ..., w_boll_rsi]
        """
        if self.index_df is None or self.index_df.empty:
            raise ValueError("指数数据为空")

        df = self.index_df.copy()
        # 重置 index，确保 date 是普通列
        df = df.reset_index()

        # 确保 date 列存在
        date_col = None
        for c in ["date", "trade_date"]:
            if c in df.columns:
                date_col = c
                break
        
        if date_col is None:
            # 尝试 index 名
            for c in df.columns:
                if str(c).lower() == "date":
                    date_col = c
                    break
        
        if date_col is None:
            raise ValueError("数据中找不到日期列（date/trade_date）")

        df = df.sort_values(date_col).reset_index(drop=True)
        dates = pd.to_datetime(df[date_col]).dt.strftime("%Y%m%d")

        # 计算技术指标
        close = df["close"]
        ema200 = _ema(close, 200)
        macd_line = _macd_line(close)
        adx_val = _adx_calc(df, 14)

        # 准备宏观数据查找表
        macro_lookup = {}
        if self.macro_df is not None and not self.macro_df.empty:
            macro_date_col = "trade_date" if "trade_date" in self.macro_df.columns else "date"
            for _, row in self.macro_df.iterrows():
                d = str(row[macro_date_col])
                macro_lookup[d] = row

        # 北向资金20日均值
        north_series = []
        if self.macro_df is not None and not self.macro_df.empty:
            macro_sorted = self.macro_df.sort_values(
                macro_date_col if macro_date_col in self.macro_df.columns else "date"
            )
            nm_col = "north_money"
            if nm_col in macro_sorted.columns:
                nm_vals = pd.to_numeric(macro_sorted[nm_col], errors="coerce")
                north_ma20 = nm_vals.rolling(20).mean()
                for i, row in macro_sorted.iterrows():
                    d = str(row[macro_date_col])
                    north_series.append({
                        "date": d,
                        "north_money": row[nm_col],
                        "north_ma20": north_ma20.get(i, None),
                    })

        north_lookup = {ns["date"]: ns for ns in north_series}

        # 逐日计算评分
        results = []
        use_macro = (self.market == "cn")
        weights = WEIGHTS_CN if use_macro else WEIGHTS_TECH

        for i in range(len(df)):
            d = dates.iloc[i] if isinstance(dates, pd.Series) else str(dates.iloc[i])
            price = float(close.iloc[i])
            ema200_v = float(ema200.iloc[i]) if not np.isnan(ema200.iloc[i]) else None
            macd_v = float(macd_line.iloc[i]) if not np.isnan(macd_line.iloc[i]) else None
            adx_v = float(adx_val.iloc[i]) if not np.isnan(adx_val.iloc[i]) else 0

            # 各指标评分
            ema200_score = _score_ema200_position(price, ema200_v) if ema200_v else 50.0
            macd_score = _score_macd_positive(macd_v)
            adx_score = _score_adx_trend(adx_v)

            # 宏观指标
            pe_score = 50.0
            north_score = 50.0
            if use_macro:
                macro_row = macro_lookup.get(d)
                if macro_row is not None:
                    pe_pct = macro_row.get("pe_percentile_10y")
                    pe_score = _score_pe_percentile(
                        float(pe_pct) if pd.notna(pe_pct) else None
                    )
                    # 北向资金
                    ns_row = north_lookup.get(d)
                    nm_val = ns_row["north_money"] if ns_row else None
                    nm_ma20 = ns_row["north_ma20"] if ns_row else None
                    if nm_val is not None and nm_ma20 is not None and pd.notna(nm_ma20):
                        north_score = _score_north_money(nm_val, nm_ma20)
                    elif ns_row and pd.notna(ns_row["north_money"]):
                        nm = float(ns_row["north_money"])
                        north_score = 80 if nm > 0 else 30

            # 加权综合评分
            if use_macro:
                total_score = (
                    weights["ema200_position"] * ema200_score +
                    weights["macd_positive"] * macd_score +
                    weights["adx_trend"] * adx_score +
                    weights["pe_percentile"] * pe_score +
                    weights["north_money"] * north_score
                )
            else:
                total_score = (
                    weights["ema200_position"] * ema200_score +
                    weights["macd_positive"] * macd_score +
                    weights["adx_trend"] * adx_score
                )

            state = score_to_state(total_score)
            strat_weights = get_strategy_weights(state)

            row = {
                "trade_date": d,
                "score": round(total_score, 2),
                "state": state,
                "ema200_score": round(ema200_score, 2),
                "macd_score": round(macd_score, 2),
                "adx_score": round(adx_score, 2),
            }
            if use_macro:
                row["pe_score"] = round(pe_score, 2)
                row["north_score"] = round(north_score, 2)

            # 策略权重
            for k, v in strat_weights.items():
                row[f"w_{k}"] = round(v, 4)

            results.append(row)

        self.regime_df = pd.DataFrame(results)
        return self.regime_df

    def to_csv(self, output_path: str = None):
        """保存到 CSV"""
        if self.regime_df is None:
            raise ValueError("请先调用 generate()")
        path = output_path or str(REGIME_CSV)
        self.regime_df.to_csv(path, index=False)
        logger.info(f"市场状态 CSV 已保存: {path} ({len(self.regime_df)} 行)")

    def get_regime(self, trade_date: str) -> dict:
        """
        查询某日的市场状态
        
        参数:
            trade_date: 日期字符串，格式 YYYYMMDD 或 YYYY-MM-DD
        返回:
            dict: {date, score, state, weights, indicators}
        """
        if self.regime_df is None or self.regime_df.empty:
            return self._default_regime(trade_date)

        # 统一日期格式
        d = trade_date.replace("-", "")
        
        row = self.regime_df[self.regime_df["trade_date"] == d]
        if row.empty:
            # 尝试找最近的一天
            dates = pd.to_numeric(self.regime_df["trade_date"], errors="coerce")
            target = int(d)
            valid = dates.dropna()
            if not valid.empty:
                idx = valid.searchsorted(target, side="right") - 1
                if 0 <= idx < len(self.regime_df):
                    row = self.regime_df.iloc[[idx]]
                else:
                    return self._default_regime(trade_date)
            else:
                return self._default_regime(trade_date)

        row = row.iloc[0]
        state = row["state"]
        weights = {k.replace("w_", ""): float(row[f"w_{k.replace('w_', '')}"]) 
                   for k in STRATEGY_KEYS if f"w_{k.replace('w_', '')}" in row.index}
        
        indicators = {
            "ema200_score": float(row.get("ema200_score", 50)),
            "macd_score": float(row.get("macd_score", 50)),
            "adx_score": float(row.get("adx_score", 50)),
        }
        if "pe_score" in row.index:
            indicators["pe_score"] = float(row.get("pe_score", 50))
        if "north_score" in row.index:
            indicators["north_score"] = float(row.get("north_score", 50))

        return {
            "date": trade_date,
            "score": float(row["score"]),
            "state": state,
            "state_cn": STATE_NAMES.get(state, "未知"),
            "weights": weights,
            "indicators": indicators,
        }

    def _default_regime(self, trade_date: str) -> dict:
        """无数据时返回默认中性状态"""
        return {
            "date": trade_date,
            "score": 50.0,
            "state": "neutral",
            "state_cn": "中性",
            "weights": get_strategy_weights("neutral"),
            "indicators": {
                "ema200_score": 50.0,
                "macd_score": 50.0,
                "adx_score": 50.0,
                "pe_score": 50.0,
                "north_score": 50.0,
            },
        }

    def get_latest(self) -> dict:
        """获取最近一个交易日的市场状态"""
        if self.regime_df is not None and not self.regime_df.empty:
            latest_date = self.regime_df["trade_date"].iloc[-1]
            return self.get_regime(str(latest_date))
        return self._default_regime("")

    def get_regime_for_backtest(self, date_str: str) -> tuple:
        """
        Backtrader 策略专用：返回 (state, weights_dict)
        date_str 格式由 Backtrader 提供（datetime.date 或 str）
        """
        if isinstance(date_str, str):
            d = date_str.replace("-", "")
        else:
            d = date_str.strftime("%Y%m%d")

        regime = self.get_regime(d)
        return regime["state"], regime["weights"]


# ============================================================
# 便捷函数：生成市场状态 CSV
# ============================================================

def generate_regime_csv(
    index_df: pd.DataFrame,
    macro_df: pd.DataFrame = None,
    market: str = "cn",
    output_path: str = None,
) -> pd.DataFrame:
    """
    生成市场状态 CSV 文件
    
    参数:
        index_df: 指数日线数据（需要有 date/open/high/low/close 列）
        macro_df: 宏观数据（可选，A股 建议提供）
        market: 市场 "cn"|"hk"|"us"
        output_path: 输出路径（默认 data/market_regime.csv）
    """
    detector = MarketRegimeDetector(index_df, macro_df, market)
    detector.generate()
    detector.to_csv(output_path)
    return detector.regime_df


if __name__ == "__main__":
    # 快速测试：用沪深300数据生成市场状态 CSV
    from data_fetcher import DataFetcher
    
    fetcher = DataFetcher()
    print("获取沪深300指数数据...")
    index_df = fetcher.get_cn_stock("399300", "2016-01-01", "2026-03-28")
    
    if index_df.empty:
        print("获取数据失败")
    else:
        print(f"获取到 {len(index_df)} 条数据")
        
        # 加载宏观数据
        macro_path = DATA_DIR / "market_macro.csv"
        macro_df = None
        if macro_path.exists():
            macro_df = pd.read_csv(macro_path)
            print(f"加载宏观数据 {len(macro_df)} 条")
        
        # 生成市场状态
        regime_df = generate_regime_csv(index_df, macro_df, market="cn")
        print(f"\n市场状态统计：")
        print(regime_df["state"].value_counts())
        print(f"\n最近10天：")
        print(regime_df.tail(10)[["trade_date", "score", "state"]].to_string(index=False))
