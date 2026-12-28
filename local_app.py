"""Local web app for AI-ROBO-ADVISOR (no AWS or external packages required)."""

import csv
import json
import math
import os
import statistics
from http.server import BaseHTTPRequestHandler, HTTPServer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PARAMS_PATH = os.path.join(BASE_DIR, "model_params.json")
CSV_PATH = os.path.join(BASE_DIR, "raw_ohlcv_top50.csv")


def load_model_params():
    with open(MODEL_PARAMS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_ticker_features():
    """Parse raw_ohlcv_top50.csv and compute latest 5 features per ticker."""
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        tickers_row = next(reader)
        fields_row = next(reader)
        next(reader)  # Date header row

        close_cols = {}
        for idx, (ticker, field) in enumerate(zip(tickers_row, fields_row)):
            if field == "Close" and ticker != "Ticker":
                close_cols[ticker] = idx

        series = {t: [] for t in close_cols}
        last_date = ""
        for row in reader:
            if not row or not row[0]:
                continue
            last_date = row[0]
            for ticker, idx in close_cols.items():
                if idx < len(row) and row[idx]:
                    try:
                        series[ticker].append(float(row[idx]))
                    except ValueError:
                        pass

    features_by_ticker = {}
    for ticker, closes in series.items():
        if len(closes) < 31:
            continue
        c_now = closes[-1]
        c_prev = closes[-2]
        return_1d = (c_now - c_prev) / c_prev if c_prev else 0.0
        sma_10 = sum(closes[-10:]) / 10.0
        sma_30 = sum(closes[-30:]) / 30.0
        rets_10 = [
            (closes[i] - closes[i - 1]) / closes[i - 1]
            for i in range(len(closes) - 10, len(closes))
            if closes[i - 1]
        ]
        volatility_10 = statistics.stdev(rets_10) if len(rets_10) > 1 else 0.0
        momentum_10 = c_now - closes[-11]
        features_by_ticker[ticker] = {
            "date": last_date,
            "close": round(c_now, 2),
            "features": [return_1d, sma_10, sma_30, volatility_10, momentum_10],
            "history": [round(c, 2) for c in closes[-60:]],
        }
    return features_by_ticker


MODEL_PARAMS = load_model_params()
TICKER_DATA = load_ticker_features()


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, x))))


def predict(features):
    coefs = MODEL_PARAMS["coefficients"]
    intercept = MODEL_PARAMS["intercept"]
    z = intercept + sum(c * f for c, f in zip(coefs, features))
    prob_up = sigmoid(z)
    return (1 if prob_up >= 0.5 else 0), prob_up


def recommend(ticker, features):
    pred, prob = predict(features)
    signal = "BUY" if pred == 1 else "HOLD/SELL"
    explanation = (
        f"The model recommends {signal} for {ticker} with {prob:.0%} confidence "
        f"based on recent price momentum and volatility. This is not financial "
        f"advice - please do your own research before trading."
    )
    return {
        "ticker": ticker,
        "recommendation": signal,
        "probability_up": round(prob, 4),
        "explanation": explanation,
        "features": [round(f, 6) for f in features],
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Robo Advisor</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 32px 16px; }
    .card { max-width: 640px; margin: 0 auto; background: #1e293b; border-radius: 12px; padding: 24px; box-shadow: 0 10px 30px rgba(0,0,0,0.35); }
    h1 { margin: 0 0 6px; font-size: 24px; }
    p.sub { margin: 0 0 20px; color: #94a3b8; font-size: 14px; }
    label { display: block; font-size: 13px; color: #cbd5e1; margin-bottom: 6px; }
    select, button { width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 15px; }
    button { margin-top: 14px; background: #2563eb; border: none; font-weight: 600; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    .result { margin-top: 22px; padding: 16px; border-radius: 10px; background: #0f172a; border: 1px solid #334155; display: none; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 13px; }
    .buy { background: #14532d; color: #86efac; }
    .hold { background: #7c2d12; color: #fdba74; }
    .meta { margin-top: 10px; font-size: 13px; color: #94a3b8; }
  </style>
</head>
<body>
  <div class="card">
    <h1>AI Robo Advisor</h1>
    <p class="sub">Local inference using <code>model_params.json</code> &amp; <code>raw_ohlcv_top50.csv</code></p>
    <label for="ticker">Select Stock Ticker</label>
    <select id="ticker"></select>
    <button onclick="getRec()">Get Recommendation</button>
    <div id="result" class="result"></div>
  </div>
  <script>
    const tickers = __TICKERS_JSON__;
    const sel = document.getElementById("ticker");
    Object.keys(tickers).sort().forEach(t => {
      const opt = document.createElement("option");
      opt.value = t;
      opt.textContent = `${t} (Last Close: $${tickers[t].close} on ${tickers[t].date})`;
      sel.appendChild(opt);
    });

    async function getRec() {
      const ticker = sel.value;
      const res = await fetch("/api/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticker })
      });
      const data = await res.json();
      const box = document.getElementById("result");
      const isBuy = data.recommendation === "BUY";
      box.style.display = "block";
      box.innerHTML = `
        <div><span class="badge ${isBuy ? "buy" : "hold"}">${data.recommendation}</span>
        <strong style="margin-left:8px;">${data.ticker}</strong> — ${(data.probability_up * 100).toFixed(1)}% probability up</div>
        <p style="margin:12px 0 0; line-height:1.5;">${data.explanation}</p>
        <div class="meta">Features [return_1d, sma_10, sma_30, vol_10, mom_10]: ${data.features.join(", ")}</div>
      `;
    }
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            page = HTML_PAGE.replace("__TICKERS_JSON__", json.dumps(TICKER_DATA)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path == "/api/recommend":
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8"))
            ticker = data.get("ticker", "AAPL").upper()
            features = data.get("features")
            if features is None:
                if ticker not in TICKER_DATA:
                    self._send_json(400, {"error": f"Unknown ticker: {ticker}"})
                    return
                features = TICKER_DATA[ticker]["features"]
            self._send_json(200, recommend(ticker, features))
        else:
            self._send_json(404, {"error": "Not found"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"AI Robo Advisor running at http://127.0.0.1:{port} ({len(TICKER_DATA)} tickers loaded)")
    server.serve_forever()
