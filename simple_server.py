"""
简化版量化交易系统 — 无需额外依赖，使用 Python 标准库运行
依赖安装完成后可切换到 app.py 获取完整功能
"""
import http.server
import json
import urllib.parse
import urllib.request
import os
from http.server import HTTPServer, BaseHTTPRequestHandler

PORT = 5000

# 读取前端 HTML
HTML_PATH = os.path.join(os.path.dirname(__file__), "templates", "index.html")
with open(HTML_PATH, "r", encoding="utf-8") as f:
    INDEX_HTML = f.read()

# 替换 HTML 中的 API 调用为提示信息（简化模式）
INSTALL_NOTICE = """
<div style="background:#1a1d2e;border:1px solid #f59e0b;border-radius:10px;padding:20px;margin:20px 0;color:#f59e0b;">
  <b>⚠️ 简化模式运行中</b><br><br>
  完整功能（回测/行情数据）需要先安装依赖包。<br>
  请在终端执行以下命令安装依赖：<br><br>
  <code style="background:#0f1117;padding:8px 12px;border-radius:6px;display:block;margin-top:8px;color:#00d4aa;">
    cd ~/quant-trader && source venv/bin/activate && pip install -r requirements.txt
  </code><br>
  安装完成后运行：<br>
  <code style="background:#0f1117;padding:8px 12px;border-radius:6px;display:block;margin-top:8px;color:#00d4aa;">
    python app.py
  </code>
</div>
"""

FULL_HTML = INDEX_HTML.replace(
    '<div class="container">',
    '<div class="container">' + INSTALL_NOTICE
)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"  [{self.address_string()}] {format % args}")

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._send(200, "text/html", FULL_HTML.encode())

        elif path == "/api/strategies":
            data = {
                "dual_ma":   {"name": "双均线策略",   "params": {"fast_period": 10, "slow_period": 30}},
                "rsi":       {"name": "RSI超买超卖",  "params": {"rsi_period": 14}},
                "macd":      {"name": "MACD策略",     "params": {"fast": 12, "slow": 26}},
                "bollinger": {"name": "布林带策略",   "params": {"period": 20}},
            }
            self._send(200, "application/json", json.dumps(data).encode())

        elif path.startswith("/api/quote"):
            self._send(200, "application/json", json.dumps({
                "error": "请先安装依赖：pip install -r requirements.txt，然后运行 python app.py"
            }).encode())

        elif path.startswith("/api/realtime"):
            self._send(200, "application/json", json.dumps({
                "error": "请先安装依赖：pip install -r requirements.txt，然后运行 python app.py"
            }).encode())

        else:
            self._send(404, "text/plain", b"Not Found")

    def do_POST(self):
        if self.path == "/api/backtest":
            self._send(200, "application/json", json.dumps({
                "error": "请先安装依赖：pip install -r requirements.txt，然后运行 python app.py"
            }).encode())
        else:
            self._send(404, "text/plain", b"Not Found")

    def _send(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", PORT), Handler)
    print()
    print("╔══════════════════════════════════════╗")
    print("║     量化交易系统（简化模式）已启动   ║")
    print("╚══════════════════════════════════════╝")
    print(f"\n👉 访问地址: http://127.0.0.1:{PORT}")
    print("👉 按 Ctrl+C 停止服务\n")
    server.serve_forever()
