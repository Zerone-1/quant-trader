"""
实时行情数据获取模块 — 支持 A股、港股、美股
- A股: 腾讯财经接口 (qt.gtimg.cn)，秒级延迟
- 港股: 东方财富接口 (双接口方案: 实时+K线)，~250ms响应
- 美股: yfinance 库
"""

import re
import json
import time
import threading
from datetime import datetime, timedelta
from loguru import logger
from typing import List, Dict, Optional


class RealtimeCache:
    """实时数据内存缓存，减少重复请求"""

    def __init__(self, ttl: int = 5):
        """
        ttl: 缓存有效期（秒），交易时段5秒，非交易时段300秒
        """
        self._cache: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._default_ttl = ttl

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            item = self._cache.get(key)
            if item and (time.time() - item["ts"]) < item["ttl"]:
                return item["data"]
            return None

    def set(self, key: str, data: dict, ttl: int = None):
        with self._lock:
            self._cache[key] = {
                "data": data,
                "ts": time.time(),
                "ttl": ttl or self._default_ttl,
            }

    def clear(self):
        with self._lock:
            self._cache.clear()


# 全局缓存实例
_cache = RealtimeCache(ttl=5)


def get_cache() -> RealtimeCache:
    return _cache


class RealtimeFetcher:
    """统一实时行情获取接口"""

    # ========== A股：腾讯财经 ==========

    @staticmethod
    def fetch_cn(symbols: List[str], names: Dict[str, str] = None) -> List[dict]:
        """
        获取A股实时行情（腾讯财经接口）
        symbols: 股票代码列表，如 ['600519', '000001']
        names:   可选，{code: name} 映射
        返回:    统一格式列表
        """
        if not symbols:
            return []

        # 构建查询参数：sh600519,sz000001,sh688008,sz300124
        queries = []
        for sym in symbols:
            sym = sym.strip()
            # A股代码前缀判断：6开头(含688科创板)→上海，0/3开头(含300创业板)→深圳
            if sym.startswith("6"):
                queries.append(f"sh{sym}")
            elif sym.startswith("0") or sym.startswith("3"):
                queries.append(f"sz{sym}")
            else:
                queries.append(f"sh{sym}")

        query_str = ",".join(queries)

        try:
            import urllib.request
            url = f"http://qt.gtimg.cn/q={query_str}"
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "http://stock.finance.qq.com/",
            })
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read().decode("gbk", errors="ignore")

            results = []
            # 解析每只股票的数据
            pattern = r'v_(\w+)="([^"]+)"'
            for match in re.finditer(pattern, raw):
                prefix = match.group(1)   # 如 sh600519
                data_str = match.group(2)
                fields = data_str.split("~")

                if len(fields) < 31:
                    continue

                # 从前缀提取纯代码
                code = prefix[2:]  # 去掉 sh/sz

                # 字段索引说明（腾讯接口v3格式）:
                #  1: 名称  3: 当前价  4: 昨收  5: 今开
                #  6: 成交量(手)  7: 外盘  8: 内盘
                #  9: 买一价  30: 时间戳(YYYYMMDDHHmmss)  31: 涨跌额  32: 涨跌幅
                #  33: 最高  34: 最低
                try:
                    name = fields[1]
                    price = float(fields[3]) if fields[3] else 0
                    last_close = float(fields[4]) if fields[4] else 0
                    open_price = float(fields[5]) if fields[5] else 0
                    high = float(fields[33]) if fields[33] else 0
                    low = float(fields[34]) if fields[34] else 0
                    volume = int(fields[6]) if fields[6] else 0  # 手
                    change = float(fields[31]) if fields[31] else 0
                    change_pct = float(fields[32]) if fields[32] else 0
                    ts_raw = fields[30]  # 20260319161419

                    # 解析时间戳
                    timestamp = ""
                    if len(ts_raw) >= 14:
                        timestamp = (f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]} "
                                     f"{ts_raw[8:10]}:{ts_raw[10:12]}:{ts_raw[12:14]}")
                    else:
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    # names 参数覆盖
                    display_name = (names or {}).get(code, "") or name

                    results.append({
                        "code": code,
                        "name": display_name,
                        "price": price,
                        "open": open_price,
                        "high": high,
                        "low": low,
                        "last_close": last_close,
                        "change": change,
                        "change_pct": change_pct,
                        "volume": volume,
                        "amount": int(float(fields[37]) * 10000) if len(fields) > 37 and fields[37] else 0,
                        "timestamp": timestamp,
                        "market": "cn",
                    })
                except (ValueError, IndexError) as e:
                    logger.warning(f"解析A股 {prefix} 数据失败: {e}")
                    continue

            return results

        except Exception as e:
            logger.error(f"获取A股实时行情失败: {e}")
            return []

    # ========== 港股：腾讯财经接口 ==========

    @staticmethod
    def fetch_hk(symbols: List[str], names: Dict[str, str] = None) -> List[dict]:
        """
        获取港股实时行情（东方财富接口）
        symbols: 港股代码列表，如 ['00700', '09988']
        names:   可选，{code: name} 映射
        """
        if not symbols:
            return []

        try:
            import urllib.request
            results = []
            
            for sym in symbols:
                try:
                    # 1. 获取实时价格数据（东方财富实时接口）
                    realtime_url = f"http://push2.eastmoney.com/api/qt/stock/get?secid=116.{sym}&fields=f43,f44,f45,f46,f47,f48,f57,f58,f60,f107,f116,f117"
                    req = urllib.request.Request(realtime_url, headers={"User-Agent": "Mozilla/5.0"})
                    
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        raw = resp.read().decode("utf-8", errors="ignore")
                    
                    realtime_data = json.loads(raw)
                    
                    if realtime_data.get('rc') != 0 or not realtime_data.get('data'):
                        logger.warning(f"东方财富港股实时接口无数据: {sym}")
                        continue
                    
                    d = realtime_data['data']
                    code = sym.zfill(5)
                    name = d.get('f58', '') or d.get('f60', '') or (names or {}).get(code, '')
                    current_price = d.get('f43', 0) / 1000  # 分→元
                    
                    if current_price <= 0:
                        logger.warning(f"东方财富港股实时价无效: {sym} = {current_price}")
                        continue
                    
                    # 2. 获取昨收价（东方财富K线接口）
                    kline_url = f"http://push2his.eastmoney.com/api/qt/stock/kline/get?secid=116.{sym}&fields1=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61&klt=101&fqt=0&end=20500000&lmt=5"
                    req = urllib.request.Request(kline_url, headers={"User-Agent": "Mozilla/5.0"})
                    
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        raw = resp.read().decode("utf-8", errors="ignore")
                    
                    kline_data = json.loads(raw)
                    
                    last_close = 0
                    if kline_data.get('rc') == 0 and kline_data.get('data'):
                        klines = kline_data['data'].get('klines', [])
                        if len(klines) >= 2:
                            # 数据按时间升序排列，最后一条是最新的
                            # 昨收价是倒数第二天的收盘价
                            last_idx = len(klines) - 2
                            yesterday = klines[last_idx].split(",")
                            last_close = float(yesterday[2])  # 昨收价
                    
                    if last_close <= 0:
                        # 如果无法获取昨收价，设为当前价（涨跌幅为0）
                        logger.warning(f"无法获取昨收价，使用当前价作为昨收价: {sym}")
                        last_close = current_price
                    
                    # 计算涨跌幅
                    change = current_price - last_close
                    change_pct = (change / last_close * 100) if last_close > 0 else 0
                    
                    # 解析其他字段
                    open_price = d.get('f46', 0) / 1000
                    high = d.get('f44', 0) / 1000
                    low = d.get('f45', 0) / 1000
                    volume = d.get('f47', 0)  # 股
                    amount = d.get('f48', 0)  # 元
                    
                    # 时间戳
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    
                    results.append({
                        "code": code,
                        "name": name,
                        "price": round(current_price, 3),
                        "open": round(open_price, 3),
                        "high": round(high, 3),
                        "low": round(low, 3),
                        "last_close": round(last_close, 3),
                        "change": round(change, 3),
                        "change_pct": round(change_pct, 2),
                        "volume": volume,
                        "amount": amount,
                        "timestamp": timestamp,
                        "market": "hk",
                    })
                    
                except Exception as e:
                    logger.warning(f"解析东方财富港股 {sym} 数据失败: {e}")
                    continue

            if results:
                return results

            # 东方财富接口没有数据时，尝试 akshare 降级
            logger.info("东方财富港股接口无数据，尝试 akshare 降级方案")
            return RealtimeFetcher._fetch_hk_akshare_fallback(symbols, names)

        except Exception as e:
            logger.error(f"获取港股实时行情失败: {e}")
            # 降级到 akshare
            logger.info("尝试 akshare 降级方案")
            return RealtimeFetcher._fetch_hk_akshare_fallback(symbols, names)

    @staticmethod
    def _fetch_hk_akshare_fallback(symbols: List[str], names: Dict[str, str] = None) -> List[dict]:
        """akshare 港股降级方案"""
        try:
            import akshare as ak
            df = ak.stock_hk_spot()

            if df is None or df.empty:
                return []

            results = []
            for sym in symbols:
                sym_filled = sym.zfill(5)
                row = df[df["代码"] == sym_filled]
                if row.empty:
                    continue

                r = row.iloc[0]
                try:
                    results.append({
                        "code": sym_filled,
                        "name": (names or {}).get(sym_filled, "") or str(r.get("中文名称", "")),
                        "price": round(float(r["最新价"]), 3),
                        "open": float(r.get("今开", 0) or 0),
                        "high": float(r.get("最高", 0) or 0),
                        "low": float(r.get("最低", 0) or 0),
                        "last_close": float(r.get("昨收", 0) or 0),
                        "change": float(r.get("涨跌额", 0) or 0),
                        "change_pct": round(float(r.get("涨跌幅", 0) or 0), 2),
                        "volume": int(float(r.get("成交量", 0) or 0)),
                        "amount": float(r.get("成交额", 0) or 0),
                        "timestamp": str(r.get("日期时间", "")),
                        "market": "hk",
                    })
                except (ValueError, KeyError) as e:
                    logger.warning(f"解析akshare港股 {sym} 失败: {e}")

            return results

        except Exception as e:
            logger.error(f"akshare 港股降级方案也失败: {e}")
            return []

    # ========== 美股：腾讯财经 ==========

    @staticmethod
    def fetch_us(symbols: List[str]) -> List[dict]:
        """
        获取美股实时行情（腾讯财经接口）
        symbols: 股票代码列表，如 ['AAPL', 'TSLA']
        """
        if not symbols:
            return []

        # 腾讯美股前缀: usAAPL
        queries = [f"us{sym.upper()}" for sym in symbols]
        query_str = ",".join(queries)

        try:
            import urllib.request
            url = f"http://qt.gtimg.cn/q={query_str}"
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "http://stock.finance.qq.com/",
            })
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read().decode("gbk", errors="ignore")

            results = []
            pattern = r'v_(us\w+)="([^"]+)"'
            for match in re.finditer(pattern, raw):
                prefix = match.group(1)
                data_str = match.group(2)
                fields = data_str.split("~")

                if len(fields) < 34:
                    continue

                code = prefix[2:]  # 去掉 us

                try:
                    # 腾讯美股字段（实测确认）:
                    # [1] 名称  [3] 当前价  [4] 昨收  [5] 今开
                    # [6] 成交量  [30] 时间  [31] 涨跌额  [32] 涨跌幅
                    # [33] 最高  [34] 最低  [37] 成交额
                    name = fields[1]
                    price = float(fields[3]) if fields[3] else 0
                    last_close = float(fields[4]) if fields[4] else 0
                    open_price = float(fields[5]) if fields[5] else 0
                    volume = int(fields[6]) if fields[6] else 0
                    ts_raw = fields[30] if len(fields) > 30 else ""
                    change = float(fields[31]) if len(fields) > 31 and fields[31] else 0
                    change_pct = float(fields[32]) if len(fields) > 32 and fields[32] else 0
                    high = float(fields[33]) if len(fields) > 33 and fields[33] else 0
                    low = float(fields[34]) if len(fields) > 34 and fields[34] else 0
                    amount = float(fields[37]) if len(fields) > 37 and fields[37] else 0

                    # 时间戳格式已经是 YYYY-MM-DD HH:MM:SS
                    timestamp = ts_raw if ts_raw else datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    results.append({
                        "code": code,
                        "name": name,
                        "price": round(price, 2),
                        "open": round(open_price, 2),
                        "high": round(high, 2),
                        "low": round(low, 2),
                        "last_close": round(last_close, 2),
                        "change": round(change, 2),
                        "change_pct": round(change_pct, 2),
                        "volume": volume,
                        "amount": round(amount, 2),
                        "timestamp": timestamp,
                        "market": "us",
                    })
                except (ValueError, IndexError) as e:
                    logger.warning(f"解析美股 {prefix} 数据失败: {e}")
                    continue

            return results

        except Exception as e:
            logger.error(f"获取美股实时行情失败: {e}")
            return []


if __name__ == "__main__":
    fetcher = RealtimeFetcher()

    print("=== 测试 A股 (茅台 600519, 平安 000001) ===")
    data = fetcher.fetch_cn(["600519", "000001"])
    for d in data:
        print(f"  {d['name']}({d['code']}): ¥{d['price']}  {d['change_pct']:+.2f}%  {d['timestamp']}")

    print("\n=== 测试 港股 (腾讯 00700, 阿里 09988) ===")
    data = fetcher.fetch_hk(["00700", "09988"])
    for d in data:
        if "error" not in d:
            print(f"  {d['name']}({d['code']}): HK${d['price']}  {d['change_pct']:+.2f}%  {d['timestamp']}")

    print("\n=== 测试 美股 (AAPL, TSLA, NVDA) ===")
    data = fetcher.fetch_us(["AAPL", "TSLA", "NVDA"])
    for d in data:
        if "error" not in d:
            print(f"  {d['name']}({d['code']}): ${d['price']}  {d['change_pct']:+.2f}%  {d['timestamp']}")
