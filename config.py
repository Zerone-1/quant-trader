"""
量化交易系统配置文件
v6: 新增市场状态相关配置
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ========== 数据源配置 ==========
# Tushare Token（可选，用于获取A股数据，需在 tushare.pro 注册）
TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")

# AKShare 无需 token，直接使用
# Yahoo Finance 无需 token

# ========== 数据库配置 ==========
DB_PATH = os.path.join(os.path.dirname(__file__), "data", "quant.db")

# ========== 回测默认参数 ==========
BACKTEST_START = "2022-01-01"
BACKTEST_END   = "2024-12-31"
INITIAL_CASH   = 1_000_000   # 初始资金 100万

# ========== v6 市场状态配置 ==========
REGIME_CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "market_regime.csv")
MACRO_CSV_PATH  = os.path.join(os.path.dirname(__file__), "data", "market_macro.csv")

# ========== 支持的市场 ==========
MARKETS = {
    "A股": "akshare",    # 沪深 A 股
    "港股": "akshare",   # 港股
    "美股": "yfinance",  # 美股
}

# ========== Web 服务配置 ==========
WEB_HOST = "127.0.0.1"
WEB_PORT = 5001
DEBUG    = True
