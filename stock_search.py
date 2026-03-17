"""
股票搜索模块 — 支持代码 + 名称模糊搜索 + 拼音首字母搜索
内置常用股票列表，并通过 baostock 动态扩充 A股全量列表

拼音首字母示例:
  mtzjj / mt  → 茅台 (guizhou maotai → gzmt)
  zgpa       → 中国平安
  byd        → 比亚迪
"""
import baostock as bs
import pandas as pd
import io, sys
from loguru import logger
from typing import List, Dict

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


def _load_cn_all() -> pd.DataFrame:
    """从 baostock 获取全量 A股代码+名称（带缓存，含拼音首字母列）"""
    global _CN_ALL_CACHE
    if _CN_ALL_CACHE is not None:
        return _CN_ALL_CACHE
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
        logger.info(f"baostock 全量股票缓存: {len(_CN_ALL_CACHE)} 只（含拼音索引）")
        return _CN_ALL_CACHE
    except Exception as e:
        sys.stdout = old_stdout
        logger.warning(f"baostock 全量列表获取失败，使用静态列表: {e}")
        static = pd.DataFrame(CN_STOCKS, columns=["code", "name"])
        _CN_ALL_CACHE = _add_pinyin_column(static)
        return _CN_ALL_CACHE


def search_stocks(q: str, market: str = "cn", limit: int = 12) -> List[Dict]:
    """
    模糊搜索股票代码或名称（支持拼音首字母）
    q: 关键词，例如 "茅台" / "600519" / "mt"（贵州茅台首字母）/ "zgpa"（中国平安）
    market: cn / hk / us / shsz / star / gem
    """
    q_lower = q.lower().strip()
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
            matched = matched.sort_values("_score").head(limit)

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
        for code, name in HK_STOCKS:
            abbr = _pinyin_abbr(name)
            if (q_lower in code.lower() or q_lower in name.lower()
                    or (_PINYIN_AVAILABLE and q_lower.isalpha() and q_lower in abbr)):
                results.append({"code": code, "name": name, "market": "hk"})
                if len(results) >= limit:
                    break

    elif api_market == "us":
        for code, name in US_STOCKS:
            abbr = _pinyin_abbr(name)
            if (q_lower in code.lower() or q_lower in name.lower()
                    or (_PINYIN_AVAILABLE and q_lower.isalpha() and q_lower in abbr)):
                results.append({"code": code, "name": name, "market": "us"})
                if len(results) >= limit:
                    break

    return results[:limit]


if __name__ == "__main__":
    print("=== 名称搜索：茅台 ===")
    print(search_stocks("茅台", "cn"))
    print("\n=== 代码前缀：600 ===")
    print(search_stocks("600", "cn", 5))
    print("\n=== 拼音首字母：mt（茅台）===")
    print(search_stocks("mt", "cn", 5))
    print("\n=== 拼音首字母：zgpa（中国平安）===")
    print(search_stocks("zgpa", "cn", 5))
    print("\n=== 拼音首字母：byd（比亚迪）===")
    print(search_stocks("byd", "cn", 5))
    print("\n=== 美股：apple ===")
    print(search_stocks("apple", "us"))
    print("\n=== 港股拼音：tx（腾讯）===")
    print(search_stocks("tx", "hk", 5))
