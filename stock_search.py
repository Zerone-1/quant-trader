"""
股票搜索模块 — 支持代码 + 名称模糊搜索 + 拼音首字母搜索
内置常用股票列表，并通过 baostock/akshare/eniu 动态扩充全量列表

数据源:
  A股: eniu.com 静态JSON（含拼音首字母，~5800只）→ baostock 兜底
  港股: akshare stock_hk_spot（新浪数据源，~2700只）→ 静态列表兜底
  美股: akshare stock_us_spot（~17000只）→ 静态列表兜底

缓存策略:
  内存缓存（进程生命周期）+ 本地 CSV 持久化（跨进程复用）
  CSV 缓存有效期 7 天，过期后后台线程自动刷新
  启动时从 CSV 加载（毫秒级），后台静默拉取最新数据

拼音首字母示例:
  mtzjj / mt  → 茅台 (guizhou maotai → gzmt)
  zgpa       → 中国平安
  byd        → 比亚迪
"""
import baostock as bs
import pandas as pd
import io, sys
import requests
import os
import threading
import time
from loguru import logger
from typing import List, Dict

# ===== CSV 持久化缓存路径 =====
_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "search_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
_HK_CACHE_FILE = os.path.join(_CACHE_DIR, "hk_stocks.csv")
_US_CACHE_FILE = os.path.join(_CACHE_DIR, "us_stocks.csv")
_CN_CACHE_FILE = os.path.join(_CACHE_DIR, "cn_stocks.csv")
_CACHE_MAX_AGE_DAYS = 7  # CSV 缓存有效期（天）

try:
    from pypinyin import lazy_pinyin, Style
    _PINYIN_AVAILABLE = True
except ImportError:
    _PINYIN_AVAILABLE = False
    logger.warning("pypinyin 未安装，拼音首字母搜索不可用。可执行: pip install pypinyin")

# ===== 静态备用列表（离线也能用）=====

CN_STOCKS = [
    # 沪深300 + 创业板热门 + 科创板热门
    ("600519", "贵州茅台"), ("000858", "五粮液"), ("000568", "泸州老窖"),
    ("600036", "招商银行"), ("000001", "平安银行"), ("601318", "中国平安"),
    ("601288", "农业银行"), ("601398", "工商银行"), ("601939", "建设银行"),
    ("600016", "民生银行"), ("601166", "兴业银行"), ("600000", "浦发银行"),
    ("300750", "宁德时代"), ("002594", "比亚迪"), ("600900", "长江电力"),
    ("601899", "紫金矿业"), ("600028", "中国石化"), ("601857", "中国石油"),
    ("600048", "保利发展"), ("000002", "万科A"),
    ("601012", "隆基绿能"), ("688599", "天合光能"), ("002475", "立讯精密"),
    ("600309", "万华化学"), ("000725", "京东方A"), ("002415", "海康威视"),
    ("300015", "爱尔眼科"), ("300122", "智飞生物"), ("600276", "恒瑞医药"),
    ("000333", "美的集团"), ("000651", "格力电器"), ("600690", "海尔智家"),
    ("601888", "中国中免"), ("600887", "伊利股份"), ("603288", "海天味业"),
    ("601728", "中国电信"), ("600941", "中国移动"), ("601881", "中国银河"),
    
    # ===== 科创板代表性股票 =====
    ("688041", "海光信息"), ("688256", "寒武纪"), ("688981", "中芯国际"),
    ("688187", "时代电气"), ("688111", "金山办公"), ("688169", "石头科技"),
    ("688005", "容百科技"), ("688008", "澜起科技"), ("688012", "中微公司"),
    ("688036", "传音控股"), ("688396", "华润微"), ("688019", "晶晨股份"),
    ("688180", "君实生物"), ("688278", "特宝生物"), ("688566", "吉贝尔"),
    ("688063", "派能科技"), ("688223", "晶科能源"), ("688390", "固德威"),
    ("688599", "天合光能"), ("688116", "天奈科技"), ("688388", "嘉元科技"),
    
    # ===== 创业板代表性股票 =====
    ("300014", "亿纬锂能"), ("300750", "宁德时代"), ("300274", "阳光电源"),
    ("300059", "东方财富"), ("300015", "爱尔眼科"), ("300122", "智飞生物"),
    ("300124", "汇川技术"), ("300142", "沃森生物"), ("300144", "宋城演艺"),
    ("300207", "欣旺达"), ("300251", "光线传媒"), ("300253", "卫宁健康"),
    ("300316", "晶盛机电"), ("300347", "泰格医药"), ("300413", "芒果超媒"),
    ("300433", "蓝思科技"), ("300496", "中科创达"), ("300558", "贝达药业"),
    ("300628", "亿联网络"), ("300750", "宁德时代"), ("300760", "迈瑞医疗"),
    ("300782", "卓胜微"), ("300832", "新产业"), ("300896", "爱美客"),
    
    # 其他热门
    ("002049", "紫光国微"), ("603501", "韦尔股份"), ("002371", "北方华创"),
    ("600030", "中信证券"), ("601688", "华泰证券"), ("601901", "方正证券"),
    ("600837", "海通证券"), ("601127", "赛力斯"), ("601360", "三六零"),
    
    # 电网相关
    ("601985", "中国核电"), ("601800", "中国交建"), ("601390", "中国中铁"),
    ("601168", "西部矿业"), ("600905", "三峡能源"), ("601615", "明阳智能"),
    ("300274", "阳光电源"), ("688223", "晶科能源"), ("002129", "中环股份"),
]
# 过滤掉无效条目
CN_STOCKS = [(c, n) for c, n in CN_STOCKS if c and n]

HK_STOCKS = [
    ("00700", "腾讯控股"), ("09988", "阿里巴巴"), ("03690", "美团"),
    ("09618", "京东集团"), ("01810", "小米集团"), ("00941", "中国移动"),
    ("00005", "汇丰控股"), ("00388", "香港交易所"), ("02318", "中国平安"),
    ("01398", "工商银行"), ("03988", "中国银行"), ("01288", "农业银行"),
    ("00939", "建设银行"), ("00386", "中国石化"), ("00857", "中国石油"),
    ("02020", "安踏体育"), ("06690", "海底捞"), ("09999", "网易"),
    ("00868", "信义玻璃"), ("02382", "舜宇光学"),
    ("01211", "比亚迪股份"), ("00175", "吉利汽车"), ("02333", "长城汽车"),
]

US_STOCKS = [
    ("AAPL", "苹果 Apple"), ("MSFT", "微软 Microsoft"), ("GOOGL", "谷歌 Alphabet"),
    ("AMZN", "亚马逊 Amazon"), ("META", "Meta"), ("TSLA", "特斯拉 Tesla"),
    ("NVDA", "英伟达 NVIDIA"), ("AMD", "AMD"), ("INTC", "英特尔 Intel"),
    ("TSM", "台积电 TSMC"), ("AVGO", "博通 Broadcom"), ("QCOM", "高通 Qualcomm"),
    ("NFLX", "奈飞 Netflix"), ("DIS", "迪士尼 Disney"), ("BABA", "阿里巴巴"),
    ("PDD", "拼多多"), ("JD", "京东"), ("BIDU", "百度"),
    ("NIO", "蔚来"), ("LI", "理想汽车"), ("XPEV", "小鹏汽车"),
    ("BRK-B", "伯克希尔"), ("JPM", "摩根大通"), ("GS", "高盛"),
    ("V", "Visa"), ("MA", "万事达"), ("PYPL", "PayPal"),
    ("WMT", "沃尔玛"), ("COST", "好市多 Costco"), ("AMGN", "安进"),
    ("PFE", "辉瑞"), ("MRNA", "Moderna"), ("LLY", "礼来"),
    ("XOM", "埃克森美孚"), ("CVX", "雪佛龙"), ("SPY", "标普500ETF"),
    ("QQQ", "纳斯达克100ETF"), ("ARKK", "ARK创新ETF"),
]

# baostock 全量 A股缓存（首次查询后缓存）
_CN_ALL_CACHE: pd.DataFrame = None
# 港股全量缓存
_HK_ALL_CACHE: pd.DataFrame = None
# 美股全量缓存
_US_ALL_CACHE: pd.DataFrame = None
# 后台刷新线程锁
_HK_LOCK = threading.Lock()
_US_LOCK = threading.Lock()


def _cache_age(filepath: str) -> float:
    """返回缓存文件年龄（秒），文件不存在返回无穷大"""
    if not os.path.exists(filepath):
        return float('inf')
    return time.time() - os.path.getmtime(filepath)


def _save_cache_csv(df: pd.DataFrame, filepath: str) -> None:
    """将 DataFrame 保存为 CSV 缓存"""
    try:
        df.to_csv(filepath, index=False, encoding='utf-8')
        logger.info(f"搜索缓存已保存: {filepath} ({len(df)} 条)")
    except Exception as e:
        logger.warning(f"保存缓存失败 {filepath}: {e}")


def _load_cache_csv(filepath: str) -> pd.DataFrame:
    """从 CSV 加载缓存，失败返回空 DataFrame"""
    try:
        df = pd.read_csv(filepath, dtype=str, keep_default_na=False)
        df = df[df["code"].str.len() > 0]  # 过滤空行
        logger.info(f"从 CSV 加载缓存: {filepath} ({len(df)} 条)")
        return df
    except Exception as e:
        logger.warning(f"加载缓存失败 {filepath}: {e}")
        return pd.DataFrame()


def _pinyin_abbr(text: str) -> str:
    """
    提取汉字拼音首字母缩写，非汉字字符原样保留（小写）。
    例: '贵州茅台' → 'gzmt',  '比亚迪' → 'byd'
    """
    if not _PINYIN_AVAILABLE or not text:
        return ""
    try:
        letters = lazy_pinyin(text, style=Style.FIRST_LETTER)
        return "".join(letters).lower()
    except Exception:
        return ""


def _add_pinyin_column(df: pd.DataFrame) -> pd.DataFrame:
    """为 DataFrame 新增 pinyin_abbr 列（首字母缩写）"""
    if _PINYIN_AVAILABLE and not df.empty:
        df = df.copy()
        df["pinyin_abbr"] = df["name"].apply(_pinyin_abbr)
    return df


def _load_cn_eniu() -> pd.DataFrame:
    """从 eniu.com 获取 A 股全量列表（含拼音首字母）
    
    过滤规则 — 只保留 A 股可交易股票：
      - 代码必须是6位纯数字
      - 首位必须是 0/3/6（深市/创业板/沪市/科创板）
      - 排除指数、B股(9)、新三板(8)、北交所(4)
    """
    try:
        resp = requests.get(
            "https://eniu.com/static/data/stock_list.json",
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        data = resp.json()
        if isinstance(data, list) and len(data) > 100:
            rows = []
            for item in data:
                code = item.get("stock_number", "")
                name = item.get("stock_name", "")
                abbr = item.get("stock_abbr", "")  # eniu 自带拼音首字母
                # A 股可交易股票：6位纯数字 + 首位 0/3/6
                # 排除: 指数(非纯数字)、B股(9)、新三板(8)、北交所(4)、指数名称
                if (code and name 
                    and code.isdigit() 
                    and len(code) == 6 
                    and code[0] in ("0", "3", "6")
                    and "指数" not in name
                    and "ETF" not in name.upper()):
                    rows.append({"code": code, "name": name, "pinyin_abbr": abbr.lower()})
            df = pd.DataFrame(rows)
            # 去重：同一代码只保留股票（排除指数冒充），优先保留拼音缩写较长的（股票名通常更长）
            if not df.empty and df["code"].duplicated().any():
                def _is_index_row(row):
                    name = str(row["name"])
                    abbr = str(row.get("pinyin_abbr", ""))
                    # 指数名特征：以数字结尾(50/300/500/1000) 或含"指数"
                    has_number_suffix = any(
                        name.endswith(n) for n in ["50", "300", "500", "1000", "指数"]
                    )
                    is_short_numeric_abbr = len(abbr) <= 3 and abbr and any(c.isdigit() for c in abbr)
                    return has_number_suffix or ("指数" in name) or is_short_numeric_abbr
                is_idx = df.apply(_is_index_row, axis=1)
                df = df[~is_idx | ~df.duplicated(subset=["code"], keep="first")]
            logger.info(f"eniu A股列表: {len(df)} 只（已过滤非可交易股票，含拼音索引）")
            return df
    except Exception as e:
        logger.warning(f"eniu A股列表获取失败: {e}")
    return pd.DataFrame()


def _load_cn_all() -> pd.DataFrame:
    """获取全量 A股代码+名称（CSV 缓存 → eniu → baostock → 静态列表）"""
    global _CN_ALL_CACHE
    if _CN_ALL_CACHE is not None:
        return _CN_ALL_CACHE

    # 1. 优先从 CSV 文件加载（毫秒级）
    if _cache_age(_CN_CACHE_FILE) < _CACHE_MAX_AGE_DAYS * 86400:
        df = _load_cache_csv(_CN_CACHE_FILE)
        if not df.empty:
            _CN_ALL_CACHE = _add_pinyin_column(df)
            logger.info(f"A股搜索: 从本地缓存加载 {len(_CN_ALL_CACHE)} 只")
            return _CN_ALL_CACHE

    # 2. 优先用 eniu（自带拼音，无需 pypinyin 计算）
    df = _load_cn_eniu()
    if not df.empty:
        _CN_ALL_CACHE = df
        _save_cache_csv(df[["code", "name", "pinyin_abbr"]], _CN_CACHE_FILE)
        return _CN_ALL_CACHE

    # 3. 回退 baostock
    try:
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        lg = bs.login()
        rs = bs.query_stock_basic(fields="code,code_name,type,status")
        data = []
        while (rs.error_code == "0") and rs.next():
            row = rs.get_row_data()
            if len(row) >= 4 and row[2] == "1" and row[3] == "1":  # 只取上市股票
                code = row[0].split(".")[1]  # "sh.600519" -> "600519"
                data.append({"code": code, "name": row[1]})
        bs.logout()
        sys.stdout = old_stdout
        df = pd.DataFrame(data)
        _CN_ALL_CACHE = _add_pinyin_column(df)
        _save_cache_csv(_CN_ALL_CACHE[["code", "name", "pinyin_abbr"]], _CN_CACHE_FILE)
        logger.info(f"baostock 全量股票缓存: {len(_CN_ALL_CACHE)} 只（含拼音索引）")
        return _CN_ALL_CACHE
    except Exception as e:
        sys.stdout = old_stdout
        logger.warning(f"baostock 全量列表获取失败，使用静态列表: {e}")
        static = pd.DataFrame(CN_STOCKS, columns=["code", "name"])
        _CN_ALL_CACHE = _add_pinyin_column(static)
        return _CN_ALL_CACHE


def _fetch_hk_from_akshare() -> pd.DataFrame:
    """从 akshare 拉取港股全量列表（内部函数）"""
    import akshare as ak
    logger.info("正在从 akshare 拉取港股全量列表（约30秒）...")
    df = ak.stock_hk_spot()
    if df is not None and not df.empty:
        df = df[["代码", "中文名称"]].copy()
        df.rename(columns={"代码": "code", "中文名称": "name"}, inplace=True)
        df["code"] = df["code"].astype(str).str.strip()
        df["name"] = df["name"].astype(str).str.strip()
        df = df[df["code"].str.match(r"^\d{5}$")]
        df = df[~df["code"].str.startswith(("8", "9"))]
        import re
        df["name"] = df["name"].apply(lambda n: re.sub(r"[－\-][ＲＷＳＨＫA-Z]{1,4}$", "", str(n)).strip())
        df = df.drop_duplicates(subset=["code"])
        return df
    return pd.DataFrame()


def _load_hk_all() -> pd.DataFrame:
    """从 akshare 获取全量港股列表（带内存+CSV双重缓存）

    优化：CSV 不存在或过期时，立即返回静态列表（不阻塞启动），
    后台刷新由 warmup_search_cache() 负责启动。
    """
    global _HK_ALL_CACHE
    if _HK_ALL_CACHE is not None:
        return _HK_ALL_CACHE

    # 1. 优先从 CSV 文件加载（毫秒级）
    if _cache_age(_HK_CACHE_FILE) < _CACHE_MAX_AGE_DAYS * 86400:
        df = _load_cache_csv(_HK_CACHE_FILE)
        if not df.empty:
            _HK_ALL_CACHE = _add_pinyin_column(df)
            logger.info(f"港股搜索: 从本地缓存加载 {len(_HK_ALL_CACHE)} 只")
            return _HK_ALL_CACHE

    # 2. CSV 不存在或过期，立即返回静态列表（不阻塞启动）
    #    后台刷新由 warmup_search_cache() 负责
    logger.info("港股缓存不可用，先使用静态列表（后台将刷新）...")
    static = pd.DataFrame(HK_STOCKS, columns=["code", "name"])
    _HK_ALL_CACHE = _add_pinyin_column(static)
    return _HK_ALL_CACHE


def _fetch_us_from_akshare() -> pd.DataFrame:
    """从 akshare 拉取美股全量列表（内部函数，可能被同步或后台调用）"""
    import akshare as ak
    logger.info("正在从 akshare 拉取美股全量列表（约2-3分钟）...")
    df = ak.stock_us_spot()
    if df is not None and not df.empty:
        df = df[["symbol", "name", "cname"]].copy()
        df.rename(columns={"symbol": "code", "cname": "name_cn", "name": "name_en"}, inplace=True)
        df["code"] = df["code"].astype(str).str.strip()
        df["name_cn"] = df["name_cn"].astype(str).str.strip()
        df["name_en"] = df["name_en"].astype(str).str.strip()
        df["name"] = df.apply(
            lambda r: r["name_cn"] if r["name_cn"] else r["name_en"], axis=1
        )
        df["search_name"] = df["name_cn"] + " " + df["name_en"]
        df = df[df["code"].str.len() >= 1]
        df = df.drop_duplicates(subset=["code"])
        return df
    return pd.DataFrame()


def _load_us_all() -> pd.DataFrame:
    """从 akshare 获取全量美股列表（带内存+CSV双重缓存）

    优化：CSV 不存在或过期时，立即返回静态列表（不阻塞启动），
    后台刷新由 warmup_search_cache() 负责启动。
    """
    global _US_ALL_CACHE
    if _US_ALL_CACHE is not None:
        return _US_ALL_CACHE

    # 1. 优先从 CSV 文件加载（毫秒级）
    if _cache_age(_US_CACHE_FILE) < _CACHE_MAX_AGE_DAYS * 86400:
        df = _load_cache_csv(_US_CACHE_FILE)
        if not df.empty:
            _US_ALL_CACHE = _add_pinyin_column(df)
            logger.info(f"美股搜索: 从本地缓存加载 {len(_US_ALL_CACHE)} 只")
            return _US_ALL_CACHE

    # 2. CSV 不存在或过期，立即返回静态列表（不阻塞启动）
    #    后台刷新由 warmup_search_cache() 负责
    logger.info("美股缓存不可用，先使用静态列表（后台将刷新）...")
    static = pd.DataFrame(US_STOCKS, columns=["code", "name"])
    _US_ALL_CACHE = _add_pinyin_column(static)
    return _US_ALL_CACHE


def search_stocks(q: str, market: str = "cn", limit: int = 12) -> List[Dict]:
    """
    模糊搜索股票代码或名称（支持拼音首字母）
    q: 关键词，例如 "茅台" / "600519" / "mt"（贵州茅台首字母）/ "zgpa"（中国平安）
    market: cn / hk / us / shsz / star / gem
    """
    q_lower = q.lower().strip()
    q_upper = q.upper().strip()
    results = []

    # 市场映射：新市场分类映射到对应的API市场
    market_mapping = {
        'shsz': 'cn',
        'star': 'cn', 
        'gem': 'cn',
        'hk': 'hk',
        'us': 'us'
    }
    
    api_market = market_mapping.get(market, market)

    if api_market == "cn":
        # 优先从 baostock 全量列表搜索（含拼音索引列）
        df = _load_cn_all()
        if not df.empty:
            # 先做精确前缀匹配（代码起始），保证靠前排列
            mask_prefix = df["code"].str.startswith(q_lower, na=False)
            # 名称包含 / 代码包含
            mask_contains = (
                df["code"].str.contains(q_lower, case=False, na=False) |
                df["name"].str.contains(q, case=False, na=False)
            )
            # 拼音首字母匹配（仅纯字母输入时启用，避免干扰代码搜索）
            mask_pinyin = pd.Series([False] * len(df), index=df.index)
            if _PINYIN_AVAILABLE and q_lower.isalpha() and "pinyin_abbr" in df.columns:
                # startswith 优先（如 zgpa→中国平安）；contains 兜底（如 mt→gzmt 贵州茅台）
                mask_pinyin = (
                    df["pinyin_abbr"].str.startswith(q_lower, na=False) |
                    df["pinyin_abbr"].str.contains(q_lower, na=False)
                )

            mask_all = mask_prefix | mask_contains | mask_pinyin
            matched = df[mask_all]
            
            # 如果是特定市场，进一步筛选
            if market in ['shsz', 'star', 'gem']:
                if market == 'shsz':
                    # 沪深主板：排除创业板和科创板
                    matched = matched[~matched['code'].str.startswith(('300', '688'))]
                elif market == 'star':
                    # 科创板：688开头
                    matched = matched[matched['code'].str.startswith('688')]
                elif market == 'gem':
                    # 创业板：300开头
                    matched = matched[matched['code'].str.startswith('300')]

            # 排序：代码前缀 > 名称含 > 拼音首字母前缀，让精确度高的靠前
            def _score(row):
                c = str(row["code"]).lower()
                n = str(row["name"])
                pa = str(row["pinyin_abbr"]) if "pinyin_abbr" in row.index else ""
                if c.startswith(q_lower): return 0
                if q_lower in c or q_lower in n.lower(): return 1
                if pa.startswith(q_lower): return 2   # 拼音完整前缀，优先度高
                if q_lower in pa: return 3             # 拼音子串
                return 4

            matched = matched.copy()
            matched["_score"] = matched.apply(_score, axis=1)
            # 动态调整 limit：纯数字前缀匹配（如搜"300"）时放大结果数，
            # 因为代码前缀可能命中数百只股票，默认12条不够用
            effective_limit = limit
            if q_lower.isdigit() and len(matched) > limit:
                effective_limit = min(len(matched), 50)  # 纯数字前缀最多50条
            matched = matched.sort_values(["_score", "code"]).head(effective_limit)

            for _, row in matched.iterrows():
                # 确定具体的市场子分类
                stock_market = 'cn'
                if row['code'].startswith('688'):
                    stock_market = 'star'
                elif row['code'].startswith('300'):
                    stock_market = 'gem'
                elif not row['code'].startswith(('300', '688')):
                    stock_market = 'shsz'
                    
                results.append({"code": row["code"], "name": row["name"], "market": stock_market})

    elif api_market == "hk":
        # 从全量港股缓存搜索（与 A 股逻辑一致）
        df = _load_hk_all()
        if not df.empty:
            mask_prefix = df["code"].str.startswith(q_lower, na=False)
            mask_contains = (
                df["code"].str.contains(q_lower, case=False, na=False) |
                df["name"].str.contains(q, case=False, na=False)
            )
            mask_pinyin = pd.Series([False] * len(df), index=df.index)
            if _PINYIN_AVAILABLE and q_lower.isalpha() and "pinyin_abbr" in df.columns:
                mask_pinyin = (
                    df["pinyin_abbr"].str.startswith(q_lower, na=False) |
                    df["pinyin_abbr"].str.contains(q_lower, na=False)
                )
            mask_all = mask_prefix | mask_contains | mask_pinyin
            matched = df[mask_all]

            def _score_hk(row):
                c = str(row["code"]).lower()
                n = str(row["name"])
                pa = str(row["pinyin_abbr"]) if "pinyin_abbr" in row.index else ""
                if c.startswith(q_lower): return 0
                if q_lower in c or q_lower in n.lower(): return 1
                if pa.startswith(q_lower): return 2
                if q_lower in pa: return 3
                return 4

            matched = matched.copy()
            matched["_score"] = matched.apply(_score_hk, axis=1)
            # 同分时按代码升序（港股5位数字代码，小的排前面更直观）
            effective_limit = limit
            if q_lower.isdigit() and len(matched) > limit:
                effective_limit = min(len(matched), 50)
            matched = matched.sort_values(["_score", "code"]).head(effective_limit)
            for _, row in matched.iterrows():
                results.append({"code": row["code"], "name": row["name"], "market": "hk"})

    elif api_market == "us":
        # 从全量美股缓存搜索（中英文名称联合匹配）
        df = _load_us_all()
        if not df.empty:
            mask_prefix = df["code"].str.startswith(q_upper, na=False)
            # 名称匹配：同时搜中文名(search_name 包含中英文)
            name_col = "search_name" if "search_name" in df.columns else "name"
            mask_contains = (
                df["code"].str.contains(q_upper, case=False, na=False) |
                df[name_col].str.contains(q, case=False, na=False)
            )
            mask_pinyin = pd.Series([False] * len(df), index=df.index)
            if _PINYIN_AVAILABLE and q_lower.isalpha() and "pinyin_abbr" in df.columns:
                mask_pinyin = (
                    df["pinyin_abbr"].str.startswith(q_lower, na=False) |
                    df["pinyin_abbr"].str.contains(q_lower, na=False)
                )
            mask_all = mask_prefix | mask_contains | mask_pinyin
            matched = df[mask_all]

            def _score_us(row):
                c = str(row["code"]).upper()
                n = str(row.get("search_name", row["name"])).lower()
                pa = str(row["pinyin_abbr"]) if "pinyin_abbr" in row.index else ""
                # ETF/衍生品惩罚（中文名含 ETF 或英文名含 ETF）
                is_etf = "etf" in n
                penalty = 2 if is_etf else 0
                # 精确匹配代码（最佳）
                if c == q_upper: return 0
                # 代码前缀匹配：短代码优先（知名股票代码通常更短）
                if c.startswith(q_upper): return 1 + len(c) * 0.001 + penalty
                # 名称包含（中英文联合搜索字段）
                if q_lower in n: return 2 + penalty
                # 代码包含
                if q_upper in c: return 3 + penalty
                # 拼音匹配
                if pa.startswith(q_lower): return 4
                if q_lower in pa: return 5
                return 6

            matched = matched.copy()
            matched["_score"] = matched.apply(_score_us, axis=1)
            effective_limit = limit
            if q_upper.isalnum() and len(matched) > limit:
                effective_limit = min(len(matched), 50)
            matched = matched.sort_values(["_score", "code"]).head(effective_limit)
            for _, row in matched.iterrows():
                results.append({"code": row["code"], "name": row["name"], "market": "us"})

    return results  # 已在各分支内部控制数量，不再二次截断


def warmup_search_cache(background: bool = True) -> None:
    """
    预热搜索缓存：
    1. 先从 CSV 快速加载到内存（毫秒级）
    2. 如果 CSV 过期，后台线程静默拉取最新数据并更新 CSV

    background=True 时，过期的缓存刷新在后台线程进行，不阻塞主线程
    background=False 时，同步等待刷新完成（用于 CLI / 测试）
    """
    # 先尝试从 CSV 快速加载（毫秒级，不阻塞）
    try:
        _load_hk_all()  # 触发 CSV 加载，若无缓存则立即返回静态列表
    except Exception as e:
        logger.warning(f"港股缓存预热失败: {e}")
    try:
        _load_us_all()  # 触发 CSV 加载，若无缓存则立即返回静态列表
    except Exception as e:
        logger.warning(f"美股缓存预热失败: {e}")

    if background:
        # 后台静默刷新过期的缓存（从 akshare 真正拉取全量数据）
        def _bg_refresh_hk():
            if _cache_age(_HK_CACHE_FILE) >= _CACHE_MAX_AGE_DAYS * 86400:
                logger.info("[后台] 港股缓存已过期，开始静默刷新...")
                try:
                    df = _fetch_hk_from_akshare()
                    if not df.empty:
                        global _HK_ALL_CACHE
                        _HK_ALL_CACHE = _add_pinyin_column(df)
                        _save_cache_csv(df, _HK_CACHE_FILE)
                        logger.info(f"[后台] 港股缓存刷新完成: {len(_HK_ALL_CACHE)} 只")
                except Exception as e:
                    logger.warning(f"[后台] 港股缓存刷新失败: {e}")

        def _bg_refresh_us():
            if _cache_age(_US_CACHE_FILE) >= _CACHE_MAX_AGE_DAYS * 86400:
                logger.info("[后台] 美股缓存已过期，开始静默刷新...")
                try:
                    df = _fetch_us_from_akshare()
                    if not df.empty:
                        global _US_ALL_CACHE
                        _US_ALL_CACHE = _add_pinyin_column(df)
                        _save_cache_csv(df[["code", "name", "search_name"]], _US_CACHE_FILE)
                        logger.info(f"[后台] 美股缓存刷新完成: {len(_US_ALL_CACHE)} 只")
                except Exception as e:
                    logger.warning(f"[后台] 美股缓存刷新失败: {e}")

        threading.Thread(target=_bg_refresh_hk, daemon=True, name="hk-cache-refresh").start()
        threading.Thread(target=_bg_refresh_us, daemon=True, name="us-cache-refresh").start()
        logger.info("搜索缓存预热完成（后台刷新已启动，启动不再阻塞）")
    else:
        # 同步模式：直接拉取
        logger.info("同步模式：开始刷新缓存...")
        try:
            df = _fetch_hk_from_akshare()
            if not df.empty:
                global _HK_ALL_CACHE
                _HK_ALL_CACHE = _add_pinyin_column(df)
                _save_cache_csv(df, _HK_CACHE_FILE)
        except Exception as e:
            logger.warning(f"港股同步刷新失败: {e}")
        try:
            df = _fetch_us_from_akshare()
            if not df.empty:
                global _US_ALL_CACHE
                _US_ALL_CACHE = _add_pinyin_column(df)
                _save_cache_csv(df[["code", "name", "search_name"]], _US_CACHE_FILE)
        except Exception as e:
            logger.warning(f"美股同步刷新失败: {e}")
        logger.info("搜索缓存预热完成（同步模式）")
