"""
数据获取模块 — 支持 A股、港股、美股
- A股/港股: baostock（稳定免费，无SSL问题）
- 美股: yfinance
"""
import baostock as bs
import yfinance as yf
import pandas as pd
from loguru import logger
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")


def _bs_login():
    """baostock 登录（忽略输出）"""
    import io, sys
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    lg = bs.login()
    sys.stdout = old_stdout
    return lg


def _bs_logout():
    import io, sys
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    bs.logout()
    sys.stdout = old_stdout


class DataFetcher:
    """统一数据获取接口"""

    # ---------- A股 ----------
    @staticmethod
    def get_cn_stock(symbol: str, start: str, end: str) -> pd.DataFrame:
        """
        获取A股日线数据（baostock）
        symbol: 如 '600519'（茅台，沪市）、'000001'（平安，深市）
        """
        try:
            logger.info(f"获取A股数据: {symbol} {start}~{end}")
            _bs_login()

            # A 股代码校验：必须是 6 位纯数字（沪深主板/创业板/科创板）
            if not (symbol.isdigit() and len(symbol) == 6):
                logger.warning(f"A 股代码格式无效: {symbol}，需要6位纯数字")
                return pd.DataFrame()

            # 自动判断交易所前缀：6开头(含688科创板)→sh，0/3开头→sz
            if symbol.startswith("6"):
                bs_code = f"sh.{symbol}"
            elif symbol.startswith("0") or symbol.startswith("3"):
                bs_code = f"sz.{symbol}"
            else:
                bs_code = f"sh.{symbol}"

            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,open,high,low,close,volume",
                start_date=start,
                end_date=end,
                frequency="d",
                adjustflag="3"   # v13: 后复权（回测需要，当前价格=实际价格）
            )

            data_list = []
            while (rs.error_code == "0") and rs.next():
                data_list.append(rs.get_row_data())

            _bs_logout()

            if not data_list:
                logger.warning(f"A股 {symbol} 未获取到数据，请检查代码和日期范围")
                return pd.DataFrame()

            df = pd.DataFrame(data_list, columns=rs.fields)
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["date"] = pd.to_datetime(df["date"])
            df.set_index("date", inplace=True)
            df.dropna(inplace=True)
            logger.info(f"A股 {symbol} 获取 {len(df)} 条记录")
            return df

        except Exception as e:
            logger.error(f"获取A股数据失败: {e}")
            try:
                _bs_logout()
            except Exception:
                pass
            return pd.DataFrame()

    # ---------- 港股 ----------
    @staticmethod
    def get_hk_stock(symbol: str, start: str, end: str) -> pd.DataFrame:
        """
        获取港股日线数据（akshare 新浪财经源）
        symbol: 如 '00700'（腾讯）、'09988'（阿里）
        注：baostock 不支持港股；东方财富接口在本机网络环境被拒；
            yfinance 易被限速；改用 akshare stock_hk_daily（新浪财经源）
        """
        try:
            import akshare as ak
            import warnings
            warnings.filterwarnings("ignore")

            logger.info(f"获取港股数据: {symbol} {start}~{end}")

            # akshare 港股代码：统一补全为5位，如 700 -> 00700
            ak_symbol = symbol.zfill(5)

            # stock_hk_daily 使用新浪财经数据源，稳定可靠
            try:
                df = ak.stock_hk_daily(symbol=ak_symbol, adjust="qfq")
            except KeyError:
                # 新浪港股库不含该股票（如部分冷门港股）
                logger.warning(f"新浪港股库未收录 {symbol}，请确认代码是否正确（如腾讯=00700，阿里=09988，美团=03690）")
                return pd.DataFrame()

            if df is None or df.empty:
                logger.warning(f"akshare港股 {symbol} 无数据，请确认代码是否正确")
                return pd.DataFrame()

            # 列名处理：reset_index 后 date 列可能在 index 或 column 中
            if df.index.name == "date" or (hasattr(df.index, "name") and df.index.name):
                df = df.reset_index()
            if "date" not in df.columns:
                df = df.reset_index()

            # 日期过滤
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start) & (df["date"] <= end)]
            df.set_index("date", inplace=True)

            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df = df[["open", "high", "low", "close", "volume"]]
            df.dropna(inplace=True)
            logger.info(f"港股 {symbol} 获取 {len(df)} 条记录")
            return df

        except Exception as e:
            logger.error(f"获取港股数据失败: {e}")
            return pd.DataFrame()

    # ---------- 美股 ----------
    @staticmethod
    def get_us_stock(symbol: str, start: str, end: str) -> pd.DataFrame:
        """
        获取美股日线数据（akshare 新浪美股源，避免 yfinance 限速）
        symbol: 如 'AAPL'、'TSLA'、'NVDA'
        """
        try:
            import akshare as ak
            import warnings
            warnings.filterwarnings("ignore")

            sym_upper = symbol.upper()
            logger.info(f"获取美股数据: {sym_upper} {start}~{end}")

            df = ak.stock_us_daily(symbol=sym_upper, adjust="qfq")
            if df is None or df.empty:
                logger.warning(f"akshare 未返回 {sym_upper} 数据")
                return pd.DataFrame()

            # 确保 date 列存在
            if df.index.name == "date" or (hasattr(df.index, "name") and df.index.name):
                df = df.reset_index()
            if "date" not in df.columns:
                df = df.reset_index()

            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start) & (df["date"] <= end)]

            if df.empty:
                logger.warning(f"美股 {sym_upper} 在 {start}~{end} 区间无数据")
                return pd.DataFrame()

            df.set_index("date", inplace=True)
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df[["open", "high", "low", "close", "volume"]]
            df.dropna(inplace=True)
            logger.info(f"美股 {sym_upper} 获取 {len(df)} 条记录")
            return df

        except Exception as e:
            logger.error(f"获取美股数据失败: {e}")
            return pd.DataFrame()

    # ---------- 实时行情 ----------
    @staticmethod
    def get_realtime_cn(symbols: list, names: dict = None) -> pd.DataFrame:
        """获取A股实时行情（非交易日自动回退最近交易日）
        
        symbols: 股票代码列表，如 ['600519', '000858']
        names:   可选，{code: name} 映射，用于补充名称字段
        """
        try:
            _bs_login()
            today    = datetime.now().strftime("%Y-%m-%d")
            lookback = (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d")
            results  = []
            for sym in symbols:
                # A股代码前缀判断：6开头(含688科创板)→上海，0/3开头→深圳
                if sym.startswith("6"):
                    prefix = "sh"
                else:
                    prefix = "sz"
                bs_code = f"{prefix}.{sym}"
                # baostock 不支持 code_name 在 k_data 查询中，名称由 names 参数提供
                rs = bs.query_history_k_data_plus(
                    bs_code,
                    "date,code,open,high,low,close,volume,pctChg",
                    start_date=lookback,
                    end_date=today,
                    frequency="d"
                )
                data_list = []
                while (rs.error_code == "0") and rs.next():
                    data_list.append(rs.get_row_data())
                if data_list:
                    row  = data_list[-1]  # 取最近一条（非交易日自动回退）
                    name = (names or {}).get(sym, "")
                    # row: date(0), code(1), open(2), high(3), low(4), close(5), volume(6), pctChg(7)
                    results.append({
                        "代码":   sym,
                        "名称":   name,
                        "日期":   row[0],
                        "最新价": row[5],
                        "涨跌幅": row[7],
                        "成交量": row[6],
                        "开盘":   row[2],
                        "最高":   row[3],
                        "最低":   row[4],
                    })
            _bs_logout()
            return pd.DataFrame(results) if results else pd.DataFrame()
        except Exception as e:
            logger.error(f"获取实时行情失败: {e}")
            try:
                _bs_logout()
            except Exception:
                pass
            return pd.DataFrame()

    @staticmethod
    def get_realtime_hk(symbols: list, names: dict = None) -> pd.DataFrame:
        """获取港股实时行情（akshare 新浪财经源，取最近一条）
        
        symbols: 港股代码列表，如 ['00700', '09988', '03690']
        names:   可选，{code: name} 映射
        """
        try:
            import akshare as ak
            import warnings
            warnings.filterwarnings("ignore")

            today    = datetime.now().strftime("%Y-%m-%d")
            lookback = (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d")
            results  = []

            for sym in symbols:
                ak_symbol = sym.zfill(5)
                try:
                    df = ak.stock_hk_daily(symbol=ak_symbol, adjust="qfq")
                except KeyError:
                    logger.warning(f"新浪港股库未收录 {sym}")
                    continue

                if df is None or df.empty:
                    logger.warning(f"港股 {sym} 无数据")
                    continue

                # 列名处理
                if df.index.name == "date" or (hasattr(df.index, "name") and df.index.name):
                    df = df.reset_index()
                if "date" not in df.columns:
                    df = df.reset_index()

                df["date"] = pd.to_datetime(df["date"])
                df = df[(df["date"] >= lookback) & (df["date"] <= today)]

                if df.empty:
                    # 取全量最后一条（非交易日回退）
                    df_all = ak.stock_hk_daily(symbol=ak_symbol, adjust="qfq")
                    if df_all.index.name:
                        df_all = df_all.reset_index()
                    if df_all.empty:
                        continue
                    df = df_all.tail(1)
                else:
                    df = df.tail(1)

                row = df.iloc[-1]
                # 计算涨跌幅（若无 pct_change 字段则手算）
                close = float(row.get("close", 0) or 0)
                open_ = float(row.get("open", close) or close)
                pct   = round((close - open_) / open_ * 100, 2) if open_ else 0
                date_str = str(row.get("date", ""))[:10]
                name = (names or {}).get(sym, "")

                results.append({
                    "代码":   sym,
                    "名称":   name,
                    "日期":   date_str,
                    "最新价": str(round(close, 3)),
                    "涨跌幅": str(pct),
                    "成交量": str(int(row.get("volume", 0) or 0)),
                    "开盘":   str(round(float(row.get("open", 0) or 0), 3)),
                    "最高":   str(round(float(row.get("high", 0) or 0), 3)),
                    "最低":   str(round(float(row.get("low", 0) or 0), 3)),
                })

            return pd.DataFrame(results) if results else pd.DataFrame()

        except Exception as e:
            logger.error(f"获取港股实时行情失败: {e}")
            return pd.DataFrame()

    @staticmethod
    def get_realtime_us(symbols: list) -> dict:
        """获取美股实时报价（akshare 新浪美股源，避免 yfinance 限速）"""
        try:
            import akshare as ak
            import warnings
            warnings.filterwarnings("ignore")
        except ImportError:
            logger.error("akshare 未安装，请运行 pip install akshare")
            return {}

        result = {}
        today    = datetime.now().strftime("%Y-%m-%d")
        lookback = (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d")

        for sym in symbols:
            try:
                sym_upper = sym.upper()
                logger.info(f"获取美股实时: {sym_upper}")
                df = ak.stock_us_daily(symbol=sym_upper, adjust="qfq")

                if df is None or df.empty:
                    logger.warning(f"akshare 未返回 {sym_upper} 数据")
                    result[sym] = {"price": None, "change_pct": None, "date": None}
                    continue

                # 确保 date 列存在
                if df.index.name == "date" or (hasattr(df.index, "name") and df.index.name):
                    df = df.reset_index()
                if "date" not in df.columns:
                    df = df.reset_index()

                df["date"] = pd.to_datetime(df["date"])
                df_recent = df[(df["date"] >= lookback) & (df["date"] <= today)]
                if df_recent.empty:
                    df_recent = df.tail(1)

                row   = df_recent.iloc[-1]
                close = float(row.get("close", 0) or 0)
                open_ = float(row.get("open",  close) or close)
                pct   = round((close - open_) / open_ * 100, 2) if open_ else 0
                date_str = str(row.get("date", ""))[:10]

                result[sym] = {
                    "price":      round(close, 2),
                    "change_pct": pct,
                    "date":       date_str,
                    "open":       round(open_, 2),
                    "high":       round(float(row.get("high", 0) or 0), 2),
                    "low":        round(float(row.get("low",  0) or 0), 2),
                    "volume":     int(row.get("volume", 0) or 0),
                }
                logger.info(f"美股 {sym_upper}: {close} ({pct:+.2f}%) @ {date_str}")
            except Exception as e:
                logger.warning(f"获取 {sym} 实时数据失败: {e}")
                result[sym] = {"price": None, "change_pct": None, "date": None}
        return result


if __name__ == "__main__":
    print("=== 测试A股 (茅台 600519) ===")
    df = DataFetcher.get_cn_stock("600519", "2024-01-01", "2024-06-30")
    print(f"获取 {len(df)} 条，最新3条:")
    print(df.tail(3))

    print("\n=== 测试美股 (苹果 AAPL) ===")
    df2 = DataFetcher.get_us_stock("AAPL", "2024-01-01", "2024-06-30")
    print(f"获取 {len(df2)} 条，最新3条:")
    print(df2.tail(3))
