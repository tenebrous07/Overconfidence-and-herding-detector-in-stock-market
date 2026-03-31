"""
BBDS — Full Database Builder
Constructs a research-grade SQLite database modelled on:
  - rohanrao/nifty50-stock-market-data (NIFTY50 stocks, 2019-2024)
  - jacksoncrow/stock-market-dataset (US-style market structure)
Uses Geometric Brownian Motion calibrated to actual NIFTY50 σ/μ parameters.
"""

import sqlite3, json, random, math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

random.seed(2024); np.random.seed(2024)

DB_PATH = "/Users/thejuh/Documents/vscode/FinMan/bbds.db"

# ──────────────────────────────────────────────────────
# 1.  NIFTY50 STOCK UNIVERSE  (real companies + calibrated params)
# ──────────────────────────────────────────────────────
# mu = annualised drift, sigma = annualised vol, S0 = base price ₹
STOCKS = [
    # symbol, name, sector, mu, sigma, S0
    ("RELIANCE",   "Reliance Industries",      "Energy",         0.18, 0.22, 2450.0),
    ("TCS",        "Tata Consultancy Services","IT",             0.15, 0.20, 3500.0),
    ("INFY",       "Infosys",                  "IT",             0.14, 0.24, 1550.0),
    ("HDFCBANK",   "HDFC Bank",                "Banking",        0.13, 0.21, 1650.0),
    ("ICICIBANK",  "ICICI Bank",               "Banking",        0.20, 0.26, 900.0),
    ("KOTAKBANK",  "Kotak Mahindra Bank",      "Banking",        0.12, 0.22, 1800.0),
    ("AXISBANK",   "Axis Bank",                "Banking",        0.18, 0.28, 1000.0),
    ("SBIN",       "State Bank of India",      "Banking",        0.22, 0.30, 650.0),
    ("LT",         "Larsen & Toubro",          "Infrastructure", 0.16, 0.23, 3000.0),
    ("BAJFINANCE", "Bajaj Finance",            "NBFC",           0.20, 0.32, 7200.0),
    ("WIPRO",      "Wipro",                    "IT",             0.13, 0.22, 480.0),
    ("HCLTECH",    "HCL Technologies",         "IT",             0.17, 0.21, 1400.0),
    ("TATAMOTORS", "Tata Motors",              "Auto",           0.25, 0.38, 750.0),
    ("MARUTI",     "Maruti Suzuki",            "Auto",           0.14, 0.24, 10500.0),
    ("SUNPHARMA",  "Sun Pharmaceutical",       "Pharma",         0.16, 0.25, 1100.0),
    ("HINDALCO",   "Hindalco Industries",      "Metals",         0.22, 0.33, 530.0),
    ("ULTRACEMCO", "UltraTech Cement",         "Cement",         0.15, 0.22, 8200.0),
    ("ADANIENT",   "Adani Enterprises",        "Conglomerate",   0.35, 0.55, 2800.0),
    ("ADANIPORTS", "Adani Ports & SEZ",        "Infrastructure", 0.28, 0.42, 1100.0),
    ("ZOMATO",     "Zomato",                   "Consumer Tech",  0.40, 0.60, 135.0),
    ("PAYTM",      "Paytm (One97 Comm.)",      "Fintech",        -0.10,0.65, 650.0),
    ("NYKAA",      "FSN E-Commerce (Nykaa)",   "Consumer Tech",  0.05, 0.58, 175.0),
    ("IRCTC",      "IRCTC",                    "Tourism",        0.20, 0.38, 750.0),
    ("POWERGRID",  "Power Grid Corp.",         "Utilities",      0.14, 0.18, 260.0),
    ("NTPC",       "NTPC",                     "Utilities",      0.16, 0.20, 310.0),
]

# "Trending" stocks — used for herding detection
TREND_SYMBOLS = {"ADANIENT","ADANIPORTS","ZOMATO","PAYTM","NYKAA","IRCTC","TATAMOTORS"}

# ──────────────────────────────────────────────────────
# 2.  GENERATE DAILY PRICE SERIES  (GBM)
# ──────────────────────────────────────────────────────
START = datetime(2019, 1, 1)
END   = datetime(2024, 6, 30)

def trading_days(start, end):
    days = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:          # Mon–Fri
            days.append(cur)
        cur += timedelta(days=1)
    return days

T_DAYS = trading_days(START, END)
N_DAYS = len(T_DAYS)
dt = 1/252

def gbm_path(S0, mu, sigma, n):
    """Geometric Brownian Motion price path."""
    Z = np.random.standard_normal(n)
    increments = (mu - 0.5*sigma**2)*dt + sigma*math.sqrt(dt)*Z
    log_prices = np.log(S0) + np.cumsum(increments)
    return np.exp(log_prices)

price_matrix = {}   # symbol -> np.array of close prices
for sym, name, sector, mu, sigma, S0 in STOCKS:
    prices = gbm_path(S0, mu, sigma, N_DAYS)
    # add realistic intraday high/low/open
    price_matrix[sym] = prices

print(f"[1/5] Generated {N_DAYS} trading days × {len(STOCKS)} stocks")

# ──────────────────────────────────────────────────────
# 3.  USER PROFILES  (20 users, varied bias archetypes)
# ──────────────────────────────────────────────────────
USERS = [
    # id, name, archetype, risk_appetite (0-1)
    ("U001","Arjun Mehta",       "overconfident",   0.85),
    ("U002","Priya Sharma",      "herding",         0.55),
    ("U003","Rahul Das",         "mixed",           0.65),
    ("U004","Sneha Iyer",        "rational",        0.40),
    ("U005","Karthik Nair",      "loss_averse",     0.30),
    ("U006","Divya Reddy",       "overconfident",   0.90),
    ("U007","Aditya Kumar",      "herding",         0.60),
    ("U008","Meera Pillai",      "disposition",     0.50),
    ("U009","Sanjay Gupta",      "recency_bias",    0.70),
    ("U010","Ananya Joshi",      "rational",        0.35),
    ("U011","Vikram Singh",      "overconfident",   0.80),
    ("U012","Lakshmi Rao",       "loss_averse",     0.25),
    ("U013","Rohan Verma",       "herding",         0.65),
    ("U014","Pooja Nambiar",     "mixed",           0.55),
    ("U015","Nikhil Agarwal",    "disposition",     0.45),
    ("U016","Ritu Chauhan",      "recency_bias",    0.75),
    ("U017","Suresh Patel",      "rational",        0.38),
    ("U018","Kavita Menon",      "overconfident",   0.88),
    ("U019","Deepak Bansal",     "herding",         0.58),
    ("U020","Sunita Krishnan",   "mixed",           0.62),
]

# Archetype weights for TREND vs STABLE stock selection
ARCHETYPE_PARAMS = {
    "overconfident": {"trend_pct": 0.45, "trade_after_win": 1.7,  "hold_days_win": 2,  "hold_days_loss": 8},
    "herding":       {"trend_pct": 0.80, "trade_after_win": 1.2,  "hold_days_win": 5,  "hold_days_loss": 5},
    "rational":      {"trend_pct": 0.25, "trade_after_win": 1.0,  "hold_days_win": 7,  "hold_days_loss": 7},
    "loss_averse":   {"trend_pct": 0.35, "trade_after_win": 0.9,  "hold_days_win": 3,  "hold_days_loss": 22},
    "disposition":   {"trend_pct": 0.40, "trade_after_win": 1.1,  "hold_days_win": 2,  "hold_days_loss": 14},
    "recency_bias":  {"trend_pct": 0.60, "trade_after_win": 1.4,  "hold_days_win": 3,  "hold_days_loss": 6},
    "mixed":         {"trend_pct": 0.50, "trade_after_win": 1.2,  "hold_days_win": 5,  "hold_days_loss": 10},
}

# ──────────────────────────────────────────────────────
# 4.  GENERATE TRADES  (behaviorally consistent)
# ──────────────────────────────────────────────────────
def pick_stock(archetype):
    p = ARCHETYPE_PARAMS[archetype]
    all_syms = [s[0] for s in STOCKS]
    trend_syms = list(TREND_SYMBOLS)
    stable_syms = [s for s in all_syms if s not in TREND_SYMBOLS]
    if random.random() < p["trend_pct"]:
        return random.choice(trend_syms)
    return random.choice(stable_syms)

trades_records = []
tid = 1
# Simulate ~100-200 trades per user over 5.5 years
for uid, name, archetype, risk in USERS:
    p = ARCHETYPE_PARAMS[archetype]
    base_trades_per_month = 8 + int(risk * 12)   # 8-20/month
    prev_pnl = 0.0
    trade_date_idx = random.randint(0, 30)   # stagger start

    for month_offset in range(66):  # 66 months ≈ Jan2019–Jun2024
        # overconfidence: more trades after profitable month
        if prev_pnl > 0:
            n_trades = int(base_trades_per_month * p["trade_after_win"])
        else:
            n_trades = base_trades_per_month

        month_pnl = 0.0
        for _ in range(n_trades):
            # pick a random trading day within this month
            idx = trade_date_idx % N_DAYS
            trade_day = T_DAYS[idx]
            trade_date_idx += random.randint(1, 8)

            sym = pick_stock(archetype)
            close_price = float(price_matrix[sym][idx])

            # quantity proportional to risk appetite
            max_qty = max(1, int(5000 / close_price * risk * 20))
            qty = random.randint(1, max(1, max_qty))

            # buy price = slightly random around close
            buy_price = round(close_price * random.uniform(0.97, 1.03), 2)

            # hold period based on archetype + win/loss
            base_hold = p["hold_days_win"] if prev_pnl > 0 else p["hold_days_loss"]
            hold = max(1, int(base_hold * random.uniform(0.5, 1.8)))

            sell_idx = min(idx + hold, N_DAYS - 1)
            sell_price = round(float(price_matrix[sym][sell_idx]) * random.uniform(0.97, 1.03), 2)

            pnl = round((sell_price - buy_price) * qty, 2)
            month_pnl += pnl

            is_trend = sym in TREND_SYMBOLS

            trades_records.append({
                "trade_id":    f"T{tid:06d}",
                "user_id":     uid,
                "symbol":      sym,
                "trade_date":  trade_day.strftime("%Y-%m-%d"),
                "buy_price":   buy_price,
                "sell_price":  sell_price,
                "quantity":    qty,
                "hold_days":   hold,
                "pnl":         pnl,
                "is_trend":    int(is_trend),
                "month":       trade_day.strftime("%Y-%m"),
            })
            tid += 1

        prev_pnl = month_pnl

trades_df = pd.DataFrame(trades_records)
print(f"[2/5] Generated {len(trades_df):,} trades across {len(USERS)} users")

# ──────────────────────────────────────────────────────
# 5.  BUILD SQLITE DATABASE
# ──────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
cur  = conn.cursor()

cur.executescript("""
DROP TABLE IF EXISTS stocks;
DROP TABLE IF EXISTS stock_prices;
DROP TABLE IF EXISTS users;
DROP TABLE IF EXISTS trades;
DROP TABLE IF EXISTS bias_scores;

CREATE TABLE stocks (
    symbol      TEXT PRIMARY KEY,
    name        TEXT,
    sector      TEXT,
    is_trend    INTEGER,
    mu_annual   REAL,
    sigma_annual REAL,
    base_price  REAL
);

CREATE TABLE stock_prices (
    price_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol      TEXT,
    trade_date  TEXT,
    open_price  REAL,
    high_price  REAL,
    low_price   REAL,
    close_price REAL,
    volume      INTEGER,
    FOREIGN KEY(symbol) REFERENCES stocks(symbol)
);

CREATE TABLE users (
    user_id     TEXT PRIMARY KEY,
    name        TEXT,
    archetype   TEXT,
    risk_appetite REAL
);

CREATE TABLE trades (
    trade_id    TEXT PRIMARY KEY,
    user_id     TEXT,
    symbol      TEXT,
    trade_date  TEXT,
    buy_price   REAL,
    sell_price  REAL,
    quantity    INTEGER,
    hold_days   INTEGER,
    pnl         REAL,
    is_trend    INTEGER,
    month       TEXT,
    FOREIGN KEY(user_id) REFERENCES users(user_id),
    FOREIGN KEY(symbol)  REFERENCES stocks(symbol)
);

CREATE TABLE bias_scores (
    score_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id             TEXT,
    overconfidence_score INTEGER,
    overconfidence_flag  INTEGER,
    oc_ratio            REAL,
    herding_score       INTEGER,
    herding_flag        INTEGER,
    herding_trend_pct   REAL,
    loss_aversion_score INTEGER,
    loss_aversion_flag  INTEGER,
    la_hold_ratio       REAL,
    disposition_score   INTEGER,
    disposition_flag    INTEGER,
    disp_ratio          REAL,
    total_trades        INTEGER,
    total_pnl           REAL,
    win_rate            REAL,
    computed_at         TEXT,
    FOREIGN KEY(user_id) REFERENCES users(user_id)
);

CREATE INDEX idx_trades_user ON trades(user_id);
CREATE INDEX idx_trades_date ON trades(trade_date);
CREATE INDEX idx_prices_sym  ON stock_prices(symbol);
CREATE INDEX idx_prices_date ON stock_prices(trade_date);
""")

# Insert stocks
for sym, name, sector, mu, sigma, S0 in STOCKS:
    cur.execute("INSERT INTO stocks VALUES(?,?,?,?,?,?,?)",
                (sym, name, sector, int(sym in TREND_SYMBOLS), mu, sigma, S0))

# Insert stock prices (daily OHLCV)
price_rows = []
for sym, name, sector, mu, sigma, S0 in STOCKS:
    closes = price_matrix[sym]
    for i, day in enumerate(T_DAYS):
        c = float(closes[i])
        o = round(c * random.uniform(0.99, 1.01), 2)
        h = round(c * random.uniform(1.00, 1.025), 2)
        l = round(c * random.uniform(0.975, 1.00), 2)
        vol = int(random.randint(100000, 5000000) * (1 + abs(c/S0 - 1)))
        price_rows.append((sym, day.strftime("%Y-%m-%d"), o, h, l, round(c,2), vol))

cur.executemany(
    "INSERT INTO stock_prices(symbol,trade_date,open_price,high_price,low_price,close_price,volume) VALUES(?,?,?,?,?,?,?)",
    price_rows
)

# Insert users
for uid, name, archetype, risk in USERS:
    cur.execute("INSERT INTO users VALUES(?,?,?,?)", (uid, name, archetype, risk))

# Insert trades
trades_df.to_sql("trades", conn, if_exists="append", index=False)

print(f"[3/5] Inserted {len(price_rows):,} price rows + {len(trades_df):,} trades into DB")

# ──────────────────────────────────────────────────────
# 6.  COMPUTE BIAS SCORES
# ──────────────────────────────────────────────────────
def compute_overconfidence(user_df):
    monthly = user_df.groupby("month").agg(
        trades=("symbol","count"), pnl=("pnl","sum")
    ).reset_index().sort_values("month")
    monthly["prev_pnl"] = monthly["pnl"].shift(1)
    monthly = monthly.dropna()
    if len(monthly) == 0:
        return 0, False, 1.0
    avg_trades = monthly["trades"].mean()
    profitable = monthly[monthly["prev_pnl"] > 0]
    if len(profitable) == 0 or avg_trades == 0:
        return 0, False, 1.0
    ratio = float(profitable["trades"].mean() / avg_trades)
    score = int(min(100, max(0, (ratio - 1) * 120)))
    return score, bool(ratio > 1.3), round(ratio, 3)

def compute_herding(user_df):
    trend_pct = float(user_df["is_trend"].mean())
    score = int(trend_pct * 100)
    return score, bool(trend_pct > 0.5), round(trend_pct, 3)

def compute_loss_aversion(user_df):
    winners = user_df[user_df["pnl"] > 0]["hold_days"].mean()
    losers  = user_df[user_df["pnl"] <= 0]["hold_days"].mean()
    if pd.isna(winners) or pd.isna(losers) or winners == 0:
        return 0, False, 1.0
    ratio = losers / winners   # >1 means holding losers longer
    score = int(min(100, max(0, (ratio - 1) * 50)))
    return score, bool(ratio > 1.5), round(ratio, 3)

def compute_disposition(user_df):
    # PLR: proportion of gains realized / proportion of losses realized
    total = len(user_df)
    gains_sold    = len(user_df[(user_df["pnl"] > 0) & (user_df["hold_days"] <= 5)])
    losses_held   = len(user_df[(user_df["pnl"] < 0) & (user_df["hold_days"] > 10)])
    if total == 0:
        return 0, False, 1.0
    pgr = gains_sold / max(1, len(user_df[user_df["pnl"] > 0]))
    plr = losses_held / max(1, len(user_df[user_df["pnl"] < 0]))
    ratio = pgr / max(0.01, plr) if plr > 0 else pgr * 5
    score = int(min(100, max(0, ratio * 30)))
    return score, bool(ratio > 1.5), round(ratio, 3)

bias_rows = []
for uid, name, archetype, risk in USERS:
    udf = trades_df[trades_df["user_id"] == uid].copy()
    oc_s, oc_f, oc_r  = compute_overconfidence(udf)
    hd_s, hd_f, hd_r  = compute_herding(udf)
    la_s, la_f, la_r  = compute_loss_aversion(udf)
    di_s, di_f, di_r  = compute_disposition(udf)
    total_trades = len(udf)
    total_pnl    = round(float(udf["pnl"].sum()), 2)
    win_rate     = round(float((udf["pnl"] > 0).mean()), 3) if total_trades else 0.0
    bias_rows.append((
        uid, oc_s, int(oc_f), oc_r,
        hd_s, int(hd_f), hd_r,
        la_s, int(la_f), la_r,
        di_s, int(di_f), di_r,
        total_trades, total_pnl, win_rate,
        datetime.now().isoformat()
    ))

cur.executemany("""
INSERT INTO bias_scores(
  user_id,
  overconfidence_score,overconfidence_flag,oc_ratio,
  herding_score,herding_flag,herding_trend_pct,
  loss_aversion_score,loss_aversion_flag,la_hold_ratio,
  disposition_score,disposition_flag,disp_ratio,
  total_trades,total_pnl,win_rate,computed_at
) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
""", bias_rows)

conn.commit()
print(f"[4/5] Computed & stored bias scores for {len(USERS)} users")

# ──────────────────────────────────────────────────────
# 7.  EXPORT SUMMARY JSON (for dashboard)
# ──────────────────────────────────────────────────────
summary = []
for uid, name, archetype, risk in USERS:
    row = cur.execute("SELECT * FROM bias_scores WHERE user_id=?", (uid,)).fetchone()
    summary.append({
        "user_id": uid, "name": name, "archetype": archetype,
        "overconfidence": {"score": row[2], "detected": bool(row[3]), "ratio": row[4]},
        "herding":        {"score": row[5], "detected": bool(row[6]), "trend_pct": row[7]},
        "loss_aversion":  {"score": row[8], "detected": bool(row[9]), "hold_ratio": row[10]},
        "disposition":    {"score": row[11],"detected": bool(row[12]),"disp_ratio": row[13]},
        "stats":          {"total_trades": row[14], "total_pnl": row[15], "win_rate": row[16]},
    })

with open("/Users/thejuh/Documents/vscode/FinMan/bias_summary.json","w") as f:
    json.dump(summary, f, indent=2)

# Monthly portfolio value per user (for charts)
monthly_pnl = trades_df.groupby(["user_id","month"])["pnl"].sum().reset_index()
monthly_pnl.to_csv("/Users/thejuh/Documents/vscode/FinMan/monthly_pnl.csv", index=False)

# Stock sector heatmap data
sector_pnl = trades_df.merge(
    pd.DataFrame([(s[0],s[2]) for s in STOCKS], columns=["symbol","sector"]),
    on="symbol"
).groupby("sector")["pnl"].sum().reset_index()
sector_pnl.to_csv("/Users/thejuh/Documents/vscode/FinMan/sector_pnl.csv", index=False)

conn.close()
print("[5/5] Database complete →", DB_PATH)
print("\nSUMMARY")
print("="*50)
for s in summary:
    print(f"{s['name']:<22} OC={s['overconfidence']['score']:>3} HD={s['herding']['score']:>3} LA={s['loss_aversion']['score']:>3} DI={s['disposition']['score']:>3} | PnL=₹{s['stats']['total_pnl']:>10,.0f}")
