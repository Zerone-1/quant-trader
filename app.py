"""
Web API 服务 — Flask 后端
"""
from flask import Flask, request, jsonify, render_template_string, send_from_directory
from flask_cors import CORS
from loguru import logger
import json, os
from config import WEB_HOST, WEB_PORT, DEBUG
from data_fetcher import DataFetcher
from backtest_engine import run_backtest
from strategies import STRATEGIES
from stock_search import search_stocks
from signal_engine import calc_signal

app = Flask(__name__)
CORS(app)

fetcher = DataFetcher()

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
    market   = request.args.get("market", "cn")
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
    market = request.args.get("market", "cn")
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
    market   = body.get("market", "cn")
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
# API: 实时行情
# ============================================================
@app.route("/api/realtime", methods=["GET"])
def realtime():
    symbols = [s.strip() for s in request.args.get("symbols", "").split(",") if s.strip()]
    market  = request.args.get("market", "cn")
    # names 参数格式：code1:name1,code2:name2
    names_raw = request.args.get("names", "")
    names = {}
    for pair in names_raw.split(","):
        if ":" in pair:
            k, v = pair.split(":", 1)
            names[k.strip()] = v.strip()

    if market == "cn":
        df = fetcher.get_realtime_cn(symbols, names=names if names else None)
        if df.empty:
            return jsonify({"error": "获取行情失败，请确认股票代码是否正确，或稍后重试"}), 500
        return jsonify(df.to_dict(orient="records"))
    elif market == "hk":
        df = fetcher.get_realtime_hk(symbols, names=names if names else None)
        if df.empty:
            return jsonify({"error": "获取港股行情失败，请确认代码是否正确（如腾讯=00700，阿里=09988，美团=03690）"}), 500
        return jsonify(df.to_dict(orient="records"))
    elif market == "us":
        data = fetcher.get_realtime_us(symbols)
        return jsonify(data)
    else:
        return jsonify({"error": "暂不支持该市场实时行情"}), 400


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    logger.info(f"量化交易服务启动中... http://{WEB_HOST}:{WEB_PORT}")
    app.run(host=WEB_HOST, port=WEB_PORT, debug=DEBUG)
