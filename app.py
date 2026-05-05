"""
Web API 服务 — Flask 后端
v6: 新增市场状态 API + 组合策略支持
v6.1: 支持细分市场 shsz/gem/star → 统一映射到 cn/hk/us
"""
from flask import Flask, request, jsonify, render_template_string, send_from_directory
from flask_cors import CORS
from loguru import logger
import json, os
from config import WEB_HOST, WEB_PORT, DEBUG
from data_fetcher import DataFetcher
from realtime_fetcher import RealtimeFetcher
from backtest_engine import run_backtest, set_regime_csv
import time
from strategies import STRATEGIES
from stock_search import search_stocks, warmup_search_cache
from signal_engine import calc_signal, calc_market_regime

app = Flask(__name__)
CORS(app)

fetcher = DataFetcher()
rt_fetcher = RealtimeFetcher()

# 启动时预热搜索缓存（从 CSV 快速加载，过期的后台静默刷新）
warmup_search_cache(background=True)

# v6: 启动时设置市场状态 CSV
_REGIME_PATH = os.path.join(os.path.dirname(__file__), "data", "market_regime.csv")
if os.path.exists(_REGIME_PATH):
    set_regime_csv(_REGIME_PATH)


# ============================================================
# 市场参数标准化：前端细分市场 → 后端统一市场代码
# ============================================================
def normalize_market(market: str) -> str:
    """
    将前端传入的细分市场值映射到后端数据获取层使用的标准市场代码。
    
    前端选项: shsz(沪深主板), gem(创业板), star(科创板), hk(港股), us(美股)
    后端需要: cn(A股), hk(港股), us(美股)
    """
    _MAPPING = {
        # A 股子市场 → 统一为 cn（数据获取层通过股票代码前缀自动区分交易所）
        'shsz': 'cn',
        'gem':  'cn',
        'star': 'cn',
        'cn':   'cn',
        # 非A股直接透传
        'hk':   'hk',
        'us':   'us',
    }
    return _MAPPING.get(market, 'cn')

# ============================================================
# 主页 — 前端 HTML（每次请求动态读取，改动无需重启）
# ============================================================
_TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "templates", "index.html")

@app.route("/")
def index():
    with open(_TEMPLATE_PATH, encoding="utf-8") as f:
        return render_template_string(f.read())


# ============================================================
# API: 策略实时信号
# ============================================================
@app.route("/api/signal", methods=["GET"])
def signal():
    """
    GET /api/signal?symbol=600519&market=cn&strategy=dual_ma
    返回当前策略信号 + 指标值 + 近期信号历史
    """
    symbol   = request.args.get("symbol", "")
    market   = normalize_market(request.args.get("market", "cn"))
    strategy = request.args.get("strategy", "dual_ma")

    if not symbol:
        return jsonify({"error": "symbol 不能为空"}), 400

    result = calc_signal(symbol, market, strategy)
    return jsonify(result)


# ============================================================
# API: 股票搜索（代码 + 名称模糊匹配）
# ============================================================
@app.route("/api/search", methods=["GET"])
def search():
    """
    GET /api/search?q=茅台&market=cn
    支持新市场分类: shsz(沪深主板), star(科创板), gem(创业板), hk(港股), us(美股)
    返回: [{"code":"600519","name":"贵州茅台","market":"shsz"}, ...]
    """
    q      = request.args.get("q", "").strip()
    market = request.args.get("market", "cn")
    
    # 兼容旧版市场名称
    market_mapping = {
        'cn': 'shsz',  # 默认A股市场改为沪深主板
        'hk': 'hk',
        'us': 'us',
        'shsz': 'shsz',
        'star': 'star',
        'gem': 'gem'
    }
    
    market = market_mapping.get(market, 'shsz')
    
    if not q:
        return jsonify([])
    results = search_stocks(q, market, limit=12)
    return jsonify(results)


# ============================================================
# API: 获取行情数据
# ============================================================
@app.route("/api/quote", methods=["GET"])
def get_quote():
    """
    GET /api/quote?symbol=600519&market=cn&start=2024-01-01&end=2024-12-31
    """
    symbol = request.args.get("symbol", "")
    market = normalize_market(request.args.get("market", "cn"))
    start  = request.args.get("start",  "2024-01-01")
    end    = request.args.get("end",    "2024-12-31")

    if not symbol:
        return jsonify({"error": "symbol 不能为空"}), 400

    if market == "cn":
        df = fetcher.get_cn_stock(symbol, start, end)
    elif market == "hk":
        df = fetcher.get_hk_stock(symbol, start, end)
    elif market == "us":
        df = fetcher.get_us_stock(symbol, start, end)
    else:
        return jsonify({"error": "market 只支持 cn/hk/us"}), 400

    if df.empty:
        return jsonify({"error": "数据获取失败"}), 500

    df = df.reset_index()
    df["date"] = df["date"].astype(str)
    return jsonify({
        "symbol": symbol,
        "market": market,
        "count":  len(df),
        "data":   df[["date","open","high","low","close","volume"]].to_dict(orient="records")
    })


# ============================================================
# API: 执行回测
# ============================================================
@app.route("/api/backtest", methods=["POST"])
def backtest():
    """
    POST /api/backtest
    Body: {
        "symbol": "600519",
        "market": "cn",
        "strategy": "dual_ma",
        "start": "2022-01-01",
        "end": "2024-01-01",
        "cash": 1000000,
        "params": {}
    }
    """
    body = request.get_json() or {}
    symbol   = body.get("symbol", "")
    market   = normalize_market(body.get("market", "cn"))
    strategy = body.get("strategy", "dual_ma")
    start    = body.get("start", "2022-01-01")
    end      = body.get("end",   "2024-01-01")
    cash     = float(body.get("cash", 1_000_000))
    params   = body.get("params", {})

    if not symbol:
        return jsonify({"error": "symbol 不能为空"}), 400
    if strategy not in STRATEGIES:
        return jsonify({"error": f"策略不存在，可用: {list(STRATEGIES.keys())}"}), 400

    result = run_backtest(symbol, market, strategy, start, end, cash, params)
    return jsonify(result)


# ============================================================
# API: 获取策略列表
# ============================================================
@app.route("/api/strategies", methods=["GET"])
def get_strategies():
    return jsonify({k: {"name": v["name"], "params": v["params"]} for k, v in STRATEGIES.items()})


# ============================================================
# API: 实时行情（使用腾讯财经等实时接口）
# ============================================================
@app.route("/api/realtime", methods=["GET"])
def realtime():
    """
    GET /api/realtime?symbols=600519,000001&market=cn&names=600519:贵州茅台,000001:平安银行
    新版使用腾讯财经等实时数据源，支持 A股/港股/美股
    """
    symbols = [s.strip() for s in request.args.get("symbols", "").split(",") if s.strip()]
    market  = normalize_market(request.args.get("market", "cn"))
    # names 参数格式：code1:name1,code2:name2
    names_raw = request.args.get("names", "")
    names = {}
    for pair in names_raw.split(","):
        if ":" in pair:
            k, v = pair.split(":", 1)
            names[k.strip()] = v.strip()

    if not symbols:
        return jsonify({"error": "请至少输入一只股票代码"}), 400

    try:
        if market == "cn":
            results = rt_fetcher.fetch_cn(symbols, names=names if names else None)
        elif market == "hk":
            results = rt_fetcher.fetch_hk(symbols, names=names if names else None)
        elif market == "us":
            results = rt_fetcher.fetch_us(symbols)
        else:
            return jsonify({"error": "暂不支持该市场实时行情"}), 400

        if not results:
            return jsonify({"error": "未获取到数据，请确认股票代码是否正确"}), 500

        resp_data = {
            "data": results,
            "count": len(results),
            "timestamp": results[0].get("timestamp", ""),
        }

        return jsonify(resp_data)

    except Exception as e:
        logger.error(f"实时行情接口异常: {e}")
        return jsonify({"error": f"获取实时行情失败: {str(e)}"}), 500


# ============================================================
# API: 市场状态（v6 新增）
# ============================================================
@app.route("/api/market-regime", methods=["GET"])
def market_regime():
    """
    GET /api/market-regime?market=cn
    返回当前市场状态：牛熊判断、评分、策略权重、各指标得分
    """
    market = normalize_market(request.args.get("market", "cn"))
    regime = calc_market_regime(market)
    return jsonify(regime)


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    logger.info(f"量化交易服务启动中... http://{WEB_HOST}:{WEB_PORT}")
    app.run(host=WEB_HOST, port=WEB_PORT, debug=DEBUG)
