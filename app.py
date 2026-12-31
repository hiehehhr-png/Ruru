import io
import math
from zoneinfo import ZoneInfo
import re
import time
import hmac
import hashlib
import secrets
from sqlalchemy import create_engine, text
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingClassifier

st.set_page_config(page_title="Market Signal Lab", page_icon="📈", layout="wide")
st.title("📈 Market Signal Lab")
st.caption("Adaptive stock research • multi-horizon forecasts • paper trading")

st.warning(
    "Experimental research only. No model can promise 55–60% accuracy or profits. "
    "Historical results can fail in live markets. This app does not place real trades."
)

def database_url():
    try:
        return st.secrets["database"]["url"]
    except Exception:
        return None

@st.cache_resource
def database():
    url = database_url() or "sqlite:///accounts.db"
    engine = create_engine(url.replace("postgresql://", "postgresql+psycopg2://", 1), pool_pre_ping=True)
    with engine.begin() as db:
        db.execute(text("create table if not exists accounts (name text primary key, salt text not null, hash text not null)"))
        db.execute(text("create table if not exists files (name text primary key, body text not null)"))
        if engine.dialect.name == "postgresql":
            for table in ("accounts", "files"):
                db.execute(text(f"alter table {table} enable row level security"))
    return engine

def scramble(password, salt):
    # Only this one-way hash is stored, never the password itself.
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000).hex()

def find_account(name):
    with database().connect() as db:
        return db.execute(text("select salt, hash from accounts where name = :n"), {"n": name}).first()

def sign_in():
    if "user" in st.session_state:
        return st.session_state["user"]
    mode = st.radio("Account", ["Sign in", "Create account"], horizontal=True)
    with st.form("sign_in"):
        name = st.text_input("Username").strip().lower()
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button(mode)
    if database_url() is None:
        st.warning("Accounts are stored temporarily and can be erased when the app restarts.")
    if submitted:
        account = find_account(name)
        if mode == "Create account":
            if not re.fullmatch(r"[a-z0-9_]{3,20}", name):
                st.error("Username: 3 to 20 letters, numbers or underscores.")
            elif len(password) < 8:
                st.error("Use a password with at least 8 characters.")
            elif account:
                st.error("That username is taken.")
            else:
                salt = secrets.token_hex(16)
                with database().begin() as db:
                    db.execute(text("insert into accounts (name, salt, hash) values (:n, :s, :h)"),
                               {"n": name, "s": salt, "h": scramble(password, salt)})
                st.session_state["user"] = name
                st.rerun()
        elif account and hmac.compare_digest(scramble(password, account[0]), account[1]):
            st.session_state["user"] = name
            st.rerun()
        else:
            time.sleep(1)  # slows down password guessing
            st.error("Wrong username or password.")
    st.stop()

USER = sign_in()
st.sidebar.caption(f"Signed in as {USER}")
if st.sidebar.button("Sign out"):
    st.session_state.clear()
    st.rerun()

# Each user's records are saved in the database under these names.
PREDICTIONS_FILE = f"prediction_log:{USER}"
TRADES_FILE = f"paper_trades:{USER}"

DEFAULT_TICKERS = "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, SPY"

FEATURE_NAMES = [
    "ret1", "ret2", "ret5", "ret10", "ret20",
    "sma5_20", "sma10_50", "dist_high20", "dist_low20",
    "vol5", "vol20", "vol_ratio", "rsi14",
    "range_pct", "volume_change", "volume_ratio"
]

@st.cache_data(ttl=900, show_spinner=False)
def download_prices(ticker, period="5y"):
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = [c for c in ["Open", "Close", "High", "Low", "Volume"] if c in df.columns]
    df = df[needed].dropna(subset=["Close"])
    # Drop today's bar until the US session is finished (assumes US-listed tickers).
    now = pd.Timestamp.now(tz="America/New_York")
    if ticker.endswith("-USD"):
        unfinished = not df.empty and df.index[-1].date() >= pd.Timestamp.now(tz="UTC").date()
    else:
        unfinished = not df.empty and df.index[-1].date() == now.date() and now.hour < 17
    if unfinished:
        df = df.iloc[:-1]
    return df

def make_features(df):
    close = df["Close"].astype(float)
    ret = close.pct_change()
    vol = ret.rolling(20).std()
    high = df["High"].astype(float) if "High" in df else close
    low = df["Low"].astype(float) if "Low" in df else close
    volume = df["Volume"].astype(float) if "Volume" in df else pd.Series(0.0, index=df.index)
    avg_volume = volume.rolling(20).mean()
    gain = ret.clip(lower=0).rolling(14).mean()
    loss = (-ret.clip(upper=0)).rolling(14).mean()
    rsi = gain / (gain + loss + 1e-12)
    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret
    out["ret2"] = close.pct_change(2)
    out["ret5"] = close.pct_change(5)
    out["ret10"] = close.pct_change(10)
    out["ret20"] = close.pct_change(20)
    out["sma5_20"] = close.rolling(5).mean() / close.rolling(20).mean() - 1
    out["sma10_50"] = close.rolling(10).mean() / close.rolling(50).mean() - 1
    out["dist_high20"] = close / high.rolling(20).max() - 1
    out["dist_low20"] = close / low.rolling(20).min() - 1
    out["vol5"] = ret.rolling(5).std()
    out["vol20"] = vol
    out["vol_ratio"] = out["vol5"] / (vol + 1e-9)
    out["rsi14"] = rsi
    out["range_pct"] = (high - low) / (close + 1e-9)
    out["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    out["volume_ratio"] = volume / (avg_volume + 1e-9)
    return out.replace([np.inf, -np.inf], np.nan)

def model():
    return HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=42
    )

def build_dataset(df, horizon):
    feats = make_features(df)
    future = df["Close"].shift(-horizon) / df["Close"] - 1
    data = feats.copy()
    data["target"] = (future > 0).astype(float)
    data["future_return"] = future
    return data.dropna()

@st.cache_data(ttl=900, show_spinner=False)
def walk_forward_score(data, horizon, max_test=100, train_limit=750):
    # Refit every five observations; all training rows precede the forecast date.
    n = len(data)
    start = max(120, n - max_test)
    predictions, actuals, dates, baseline = [], [], [], []
    last_model, majority = None, None
    for i in range(start, n):
        if last_model is None or i % 5 == 0:
            # Only rows whose outcome was already known on day i.
            end = i - horizon + 1
            train = data.iloc[max(0, end - train_limit):end]
            if len(train) < 100 or train["target"].nunique() < 2:
                continue
            last_model = model()
            last_model.fit(train[FEATURE_NAMES], train["target"].astype(int))
            majority = int(train["target"].mean() >= 0.5)
        row = data.iloc[[i]]
        p = float(last_model.predict_proba(row[FEATURE_NAMES])[0, 1])
        predictions.append(p)
        actuals.append(int(row["target"].iloc[0]))
        dates.append(row.index[0])
        baseline.append(majority)
    if not predictions:
        return None
    pred = np.array(predictions)
    act = np.array(actuals)
    return {
        "accuracy": float(np.mean((pred >= 0.5) == act)),
        "n": len(act),
        "baseline": float(np.mean(np.array(baseline) == act)),
        "predictions": pred,
        "actuals": act,
        "dates": dates
    }

def latest_probability(df, horizon, train_limit=750):
    feats = make_features(df)
    labeled = build_dataset(df, horizon)
    if len(labeled) < 120:
        return None
    latest = feats.dropna().iloc[[-1]]
    train = labeled.iloc[-train_limit:]
    if train["target"].nunique() < 2:
        return None
    clf = model()
    clf.fit(train[FEATURE_NAMES], train["target"].astype(int))
    return float(clf.predict_proba(latest[FEATURE_NAMES])[0, 1])

def load_csv(path, cols):
    with database().connect() as db:
        body = db.execute(text("select body from files where name = :n"), {"n": path}).scalar()
    return pd.DataFrame(columns=cols) if body is None else pd.read_csv(io.StringIO(body))

def save_csv(df, path):
    with database().begin() as db:
        db.execute(text("insert into files (name, body) values (:n, :b) "
                        "on conflict (name) do update set body = excluded.body"),
                   {"n": path, "b": df.to_csv(index=False)})

def delete_csv(path):
    with database().begin() as db:
        db.execute(text("delete from files where name = :n"), {"n": path})

def live_price(ticker):
    # Recent 1-minute bars. Display only: never fed into forecasts.
    try:
        bars = yf.download(ticker, period="1d", interval="1m", progress=False, auto_adjust=True)
    except Exception:
        return pd.DataFrame()
    if isinstance(bars.columns, pd.MultiIndex):
        bars.columns = bars.columns.get_level_values(0)
    return bars.dropna(subset=["Close"]) if "Close" in bars.columns else pd.DataFrame()

@st.cache_data(ttl=900, show_spinner=False)
def model_odds(ticker, horizon, period, train_limit):
    df = download_prices(ticker, period)
    return None if df.empty else latest_probability(df, horizon, train_limit)

def today_odds(ticker, period, train_limit):
    # Returns (chance of finishing above the previous close, how it was worked out).
    df = download_prices(ticker, period)
    if df.empty:
        return None, "No data"
    crypto = ticker.endswith("-USD")
    now = pd.Timestamp.now(tz="UTC" if crypto else "America/New_York")
    today = pd.Timestamp(now.date())
    bars = live_price(ticker)
    before = df[df.index < today]
    started = not bars.empty and bars.index[-1].date() == now.date() and not before.empty
    if not started:
        return model_odds(ticker, 1, period, train_limit), "Model, next session"
    move = float(bars["Close"].iloc[-1]) / float(before["Close"].iloc[-1]) - 1
    if crypto:
        left = 1 - (now - now.normalize()) / pd.Timedelta(days=1)
    else:
        left = (now.normalize() + pd.Timedelta(hours=16) - now) / pd.Timedelta(hours=6.5)
    if left <= 0:
        return (1.0 if move > 0 else 0.0), ("Closed up" if move > 0 else "Closed not up")
    # How much the price usually moves in a day, scaled to the time remaining.
    swing = float((before["Close"] / before["Open"] - 1).tail(60).std())
    if not swing > 0:
        return None, "Not enough data"
    spread = swing * math.sqrt(min(max(left, 1 / 390), 1.0))
    chance = 0.5 * (1 + math.erf(move / (spread * math.sqrt(2))))
    return min(max(chance, 0.01), 0.99), f"Live estimate, {move:+.2%} so far"

def percent(p):
    return "-" if p is None else f"{p:.0%}"

@st.fragment(run_every=60)
def show_live(ticker, last_close, close_date):
    chance, how = today_odds(ticker, period, train_limit)
    st.metric("Odds of finishing today UP", percent(chance))
    st.caption(how)
    bars = live_price(ticker)
    if bars.empty:
        st.info("No live price available right now.")
        return
    price = float(bars["Close"].iloc[-1])
    when = bars.index[-1]
    if when.tzinfo:
        when = when.tz_convert("America/New_York")
    change = price / last_close - 1 if bars.index[-1].date() != close_date else None
    st.metric(f"{ticker} live price", f"${price:,.2f}", None if change is None else f"{change:+.2%}")
    st.caption(f"Last trade shown: {when:%b %d, %I:%M %p} New York time. Refreshes every minute and may be delayed.")
    st.line_chart(bars["Close"])

def track_record(df, horizon, train_limit, max_test):
    score = walk_forward_score(build_dataset(df, horizon), horizon, train_limit=train_limit, max_test=max_test)
    if score is None:
        return None
    h = pd.DataFrame({"Probability": score["predictions"], "Actual": score["actuals"]})
    groups = pd.cut(h["Probability"], [0, 0.4, 0.5, 0.6, 1.0], include_lowest=True, right=False,
                    labels=["Under 40%", "40-50%", "50-60%", "60% or higher"])
    table = h.groupby(groups, observed=False)["Actual"].agg(["size", "mean"])
    return pd.DataFrame({
        "Model said": table.index.astype(str),
        "Times": table["size"].values,
        "Actually rose": ["-" if n == 0 else f"{m:.0%}" for n, m in zip(table["size"], table["mean"])],
    }), float(h["Actual"].mean()), len(h)

def record_forecast(ticker, horizon, asof, probability, close):
    log = load_csv(PREDICTIONS_FILE, ["ticker", "horizon", "asof", "prob_up", "close", "actual_up", "resolved"])
    key = (log["ticker"].astype(str) == ticker) & (pd.to_numeric(log["horizon"], errors="coerce") == horizon) & (log["asof"].astype(str) == str(asof))
    if not key.any():
        log.loc[len(log)] = [ticker, horizon, str(asof), probability, close, np.nan, False]
        save_csv(log, PREDICTIONS_FILE)

def resolve_forecasts(price_cache):
    log = load_csv(PREDICTIONS_FILE, ["ticker", "horizon", "asof", "prob_up", "close", "actual_up", "resolved"])
    changed = False
    for idx, row in log.iterrows():
        if str(row.get("resolved", False)).lower() in ("true", "1"):
            continue
        ticker = str(row["ticker"])
        if ticker not in price_cache or price_cache[ticker].empty:
            continue
        prices = price_cache[ticker]["Close"].dropna()
        try:
            asof = pd.Timestamp(row["asof"])
            future_dates = prices.index[prices.index > asof]
            h = int(row["horizon"])
            if len(future_dates) >= h:
                future_close = float(prices.loc[future_dates[h-1]])
                base = float(prices.loc[asof]) if asof in prices.index else float(row["close"])
                actual_up = int(future_close > base)
                log.at[idx, "actual_up"] = actual_up
                log.at[idx, "resolved"] = True
                changed = True
        except Exception:
            continue
    if changed:
        save_csv(log, PREDICTIONS_FILE)
    return log

@st.cache_data(ttl=20, show_spinner=False)
def quote(ticker):
    # (latest price, True if it traded in the last 20 minutes)
    bars = live_price(ticker)
    if bars.empty:
        return None, False
    last = bars.index[-1]
    last = last.tz_localize("America/New_York") if last.tzinfo is None else last
    fresh = pd.Timestamp.now(tz="UTC") - last <= pd.Timedelta(minutes=20)
    return float(bars["Close"].iloc[-1]), fresh

def current_value(ticker, prices):
    price, _ = quote(ticker)
    if price is None:
        df = prices.get(ticker, pd.DataFrame())
        price = np.nan if df.empty else float(df["Close"].iloc[-1])
    return price

def with_live(ticker, period):
    # Daily closes, plus today's latest price while the day is unfinished.
    df = download_prices(ticker, period)
    if df.empty:
        return pd.Series(dtype=float)
    closes = df["Close"].copy()
    bars = live_price(ticker)
    if not bars.empty:
        day = pd.Timestamp(bars.index[-1].date())
        if day > closes.index[-1]:
            closes.loc[day] = float(bars["Close"].iloc[-1])
    return closes

def portfolio_state(prices, path=None):
    trades = load_csv(path or TRADES_FILE, ["timestamp", "ticker", "side", "shares", "price", "cash_delta"])
    cash = 1000.0
    holdings = {}
    for _, tr in trades.iterrows():
        cash += float(tr["cash_delta"])
        ticker = str(tr["ticker"])
        holdings[ticker] = holdings.get(ticker, 0.0) + (1 if tr["side"] == "BUY" else -1) * float(tr["shares"])
    holdings = {k: v for k, v in holdings.items() if v > 1e-9}
    market_value = 0.0
    for ticker, shares in holdings.items():
        price = current_value(ticker, prices)
        if np.isfinite(price):
            market_value += shares * price
    return cash, holdings, market_value, trades

with st.sidebar:
    st.header("Market universe")
    ticker_text = st.text_area("Tickers for leaderboard (comma-separated)", DEFAULT_TICKERS, height=100)
    period = st.selectbox("Price history", ["2y", "5y", "10y", "max"], index=1)
    train_limit = st.slider("Maximum training observations", 250, 1500, 750, 50)
    max_test = st.slider("Recent backtest predictions", 30, 250, 100, 10)
    st.caption("Daily bars are updated after the market data provider publishes them.")

tickers = list(dict.fromkeys([x.strip().upper() for x in ticker_text.split(",") if x.strip()]))
if not tickers:
    st.error("Enter at least one ticker.")
    st.stop()

tabs = st.tabs(["Forecasts", "Leaderboard", "Accuracy tracker", "Paper trading", "How it works", "Watchlist", "Vs SPY", "Friends", "Likely to rise", "Auto invest"])

with st.spinner("Loading daily market history..."):
    held = load_csv(TRADES_FILE, ["ticker"])["ticker"].astype(str).tolist()
    prices = {t: download_prices(t, period) for t in dict.fromkeys(tickers + held + load_csv(PREDICTIONS_FILE, ["ticker"])["ticker"].astype(str).tolist())}

with tabs[0]:
    st.subheader("Tomorrow and next 5 trading days")
    selected = st.text_input("Type a stock ticker (for example AAPL or F)", tickers[0]).strip().upper() or tickers[0]
    if selected not in prices:
        prices[selected] = download_prices(selected, period)
    df = prices[selected]
    if df.empty:
        st.error(f"No price data found for {selected}.")
    else:
        close = float(df["Close"].iloc[-1])
        asof = df.index[-1].date()
        one = latest_probability(df, 1, train_limit)
        five = latest_probability(df, 5, train_limit)
        show_live(selected, close, asof)
        a, b, c = st.columns(3)
        a.metric("Latest close", f"${close:,.2f}")
        b.metric("Tomorrow: chance of UP", "Not enough data" if one is None else f"{one:.1%}")
        c.metric("5 trading days: chance UP", "Not enough data" if five is None else f"{five:.1%}")
        st.caption(f"Forecast based on completed daily data through {asof}. Five-day forecast means the close five trading sessions later is above the latest close.")
        if one is not None:
            record_forecast(selected, 1, asof, one, close)
        if five is not None:
            record_forecast(selected, 5, asof, five, close)
        st.subheader("Do the odds come true?")
        for horizon, label in ((1, "Tomorrow"), (5, "5 trading days")):
            record = track_record(df, horizon, train_limit, max_test)
            st.markdown(f"**{label}**")
            if record is None:
                st.write("Not enough data.")
                continue
            table, rose, n = record
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.caption(f"Across all {n} past tests it rose {rose:.0%} of the time. Useful odds should show higher groups rising more often. Small groups are mostly luck.")

        chart = go.Figure()
        chart.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name=selected))
        chart.update_layout(title=f"{selected} adjusted daily price history", xaxis_title="Date", yaxis_title="Price ($)", xaxis_rangeslider_visible=False)
        st.plotly_chart(chart, use_container_width=True)
        st.caption("Probabilities are model scores, not guaranteed outcomes, price targets, or personalized investment recommendations.")

with tabs[3]:
    st.subheader("Paper trading")
    st.caption("Virtual account starts with $1,000. Trades use the latest price and only go through while that market is trading; no broker is connected.")
    cash, holdings, market_value, trades = portfolio_state(prices)
    equity = cash + market_value
    x1, x2, x3 = st.columns(3)
    x1.metric("Virtual cash", f"${cash:,.2f}")
    x2.metric("Holdings value", f"${market_value:,.2f}")
    x3.metric("Account equity", f"${equity:,.2f}", f"{equity-1000:+,.2f}")
    with st.form("paper_trade_form"):
        choices = list(dict.fromkeys(tickers + ([selected] if not prices[selected].empty else [])))
        trade_ticker = st.selectbox("Stock", choices, key="trade_ticker")
        side = st.radio("Action", ["BUY", "SELL"], horizontal=True)
        amount = st.number_input("Dollar amount", min_value=1.0, max_value=100000.0, value=25.0, step=1.0)
        submit = st.form_submit_button("Submit paper trade")
    if submit:
        quote.clear()
        price, fresh = quote(trade_ticker)
        if price is None or not fresh:
            st.error("No up-to-date price, so the trade was not made. The market for this ticker may be closed.")
        else:
            shares = amount / price
            if side == "BUY" and amount > cash:
                st.error("Not enough virtual cash.")
            elif side == "SELL" and shares > holdings.get(trade_ticker, 0.0) + 0.01 / price:
                st.error("You do not own enough shares for that paper sale.")
            else:
                if side == "SELL":
                    shares = min(shares, holdings[trade_ticker])
                    amount = shares * price
                delta = -amount if side == "BUY" else amount
                logtrades = load_csv(TRADES_FILE, ["timestamp", "ticker", "side", "shares", "price", "cash_delta"])
                logtrades.loc[len(logtrades)] = [datetime.now(timezone.utc).isoformat(), trade_ticker, side, shares, price, delta]
                save_csv(logtrades, TRADES_FILE)
                st.success(f"Paper {side.lower()} recorded: {shares:.6f} shares of {trade_ticker} at ${price:.2f}.")
                st.rerun()
    if holdings:
        st.write("**Open positions**")
        pos_rows = []
        for t, shares in holdings.items():
            px = current_value(t, prices)
            pos_rows.append({"Ticker": t, "Today UP": percent(today_odds(t, period, train_limit)[0]), "Shares": shares, "Last price": px, "Market value": shares * px if np.isfinite(px) else np.nan})
        st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)
    if not trades.empty:
        st.write("**Recent paper trades**")
        st.dataframe(trades.tail(20).iloc[::-1], use_container_width=True, hide_index=True)
    if st.button("Reset paper account to $1,000", type="secondary"):
        delete_csv(TRADES_FILE)
        st.rerun()

with tabs[2]:
    st.subheader("Daily prediction accuracy tracker")
    log = resolve_forecasts(prices)
    resolved = log[log["actual_up"].notna()].copy() if not log.empty else log
    if resolved.empty:
        st.info("No forecasts have matured yet. The app logs forecasts and scores them after the relevant 1- or 5-session outcome becomes available. Keep the app's data files when redeploying if you want to preserve the log.")
    else:
        resolved["correct"] = ((pd.to_numeric(resolved["prob_up"]) >= 0.5).astype(int) == pd.to_numeric(resolved["actual_up"]).astype(int))
        summary = resolved.groupby(["ticker", "horizon"]).agg(
            Forecasts=("correct", "size"), Correct=("correct", "sum"), Accuracy=("correct", "mean")
        ).reset_index()
        summary["Horizon"] = summary["horizon"].map({1: "1 day", 5: "5 days"})
        summary["Accuracy"] = summary["Accuracy"].map(lambda x: f"{x:.1%}")
        st.dataframe(summary[["ticker", "Horizon", "Forecasts", "Correct", "Accuracy"]], use_container_width=True, hide_index=True)
        st.metric("All resolved forecasts", f"{resolved['correct'].mean():.1%}", f"{int(resolved['correct'].sum())} correct / {len(resolved)}")
        st.dataframe(resolved[["ticker", "horizon", "asof", "prob_up", "actual_up", "correct"]].tail(30), use_container_width=True, hide_index=True)
    st.caption("The tracker only counts a forecast once its future outcome is available. It does not count overlapping forecasts as independent evidence.")

with tabs[1]:
    st.subheader("Model leaderboard")
    st.write("Ranked by edge: walk-forward accuracy minus always guessing the training-period majority. A higher score is not proof of future performance.")
    settings = (tuple(tickers), period, train_limit, max_test)
    if st.button("Run leaderboard (can take a few minutes)"):
        rows = []
        progress = st.progress(0)
        for idx, ticker in enumerate(tickers):
            df = prices.get(ticker, pd.DataFrame())
            if not df.empty:
                for horizon in [1, 5]:
                    data = build_dataset(df, horizon)
                    score = walk_forward_score(data, horizon, max_test=max_test, train_limit=train_limit)
                    if score:
                        rows.append({
                            "Ticker": ticker, "Horizon": "1 day" if horizon == 1 else "5 days",
                            "Accuracy": score["accuracy"], "Always-majority baseline": score["baseline"],
                            "Edge": score["accuracy"] - score["baseline"], "Predictions": score["n"]
                        })
            progress.progress((idx + 1) / len(tickers))
        progress.empty()
        st.session_state["board"] = (settings, rows)
    saved = st.session_state.get("board")
    rows = saved[1] if saved and saved[0] == settings else []
    if rows:
        board = pd.DataFrame(rows).sort_values(["Edge", "Predictions"], ascending=[False, False])
        display = board.copy()
        display["Accuracy"] = display["Accuracy"].map(lambda x: f"{x:.1%}")
        display["Always-majority baseline"] = display["Always-majority baseline"].map(lambda x: f"{x:.1%}")
        display["Edge"] = display["Edge"].map(lambda x: f"{x * 100:+.1f} pts")
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.caption("Walk-forward testing: each forecast is made using earlier observations only. Model refits periodically during the test window.")
    else:
        st.info("Press the button to build the leaderboard.")

with tabs[4]:
    st.subheader("How the learning and testing works")
    st.markdown("""
    - **Learning:** a gradient-boosted decision-tree classifier learns relationships between past returns, momentum, moving-average trends, volatility, RSI-style strength, daily range, and volume.
    - **Tomorrow:** estimates whether the next trading session's adjusted close will be above the latest close.
    - **Five sessions:** estimates whether the close five trading sessions later will be above the latest close.
    - **Leaderboard:** compares tickers using chronological walk-forward tests, where training data comes before each tested forecast.
    - **Accuracy tracker:** saves each forecast and checks it against the later realized close.
    - **Paper trading:** tracks virtual cash and shares using latest daily closes. It is not a live brokerage connection.

    ### Important limitations
    This is a prototype. Daily prices can be revised; news, earnings, market gaps, spreads, taxes, and execution prices are not modeled. The tracker and paper account are saved under your account.
    """)

@st.cache_data(ttl=900, show_spinner=False)
def odds(ticker, period, train_limit):
    df = download_prices(ticker, period)
    if df.empty:
        return "No data", "No data"
    result = []
    for horizon in (1, 5):
        p = latest_probability(df, horizon, train_limit)
        result.append("Not enough data" if p is None else f"{p:.1%}")
    return tuple(result)

@st.fragment(run_every=60)
def show_watchlist(names):
    rows = []
    for name in names:
        bars = live_price(name)
        tomorrow, five = odds(name, period, train_limit)
        rows.append({"Ticker": name,
                     "Live price": "-" if bars.empty else f"${float(bars['Close'].iloc[-1]):,.2f}",
                     "Today UP": percent(today_odds(name, period, train_limit)[0]),
                     "Tomorrow UP": tomorrow, "5 days UP": five})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Refreshes every minute. Prices may be delayed; odds use completed daily closes.")

with tabs[5]:
    st.subheader("My watchlist")
    path = f"watchlist:{USER}"
    saved = load_csv(path, ["ticker"])["ticker"].astype(str).tolist()
    typed = st.text_input("Tickers, separated by commas (up to 8)", ", ".join(saved))
    if st.button("Save watchlist"):
        saved = list(dict.fromkeys(t.strip().upper() for t in typed.split(",") if t.strip()))[:8]
        save_csv(pd.DataFrame({"ticker": saved}), path)
    if saved:
        show_watchlist(saved)

with tabs[6]:
    st.subheader("My paper account vs. SPY")
    trades = portfolio_state(prices)[3]
    spy = with_live("SPY", period)
    if trades.empty or spy.empty:
        st.info("Make a paper trade to start the comparison.")
    else:
        # The trading day each trade belongs to.
        when = pd.to_datetime(trades["timestamp"], utc=True, format="ISO8601").dt.tz_convert("America/New_York")
        days = when.dt.tz_localize(None).dt.normalize()
        position = np.minimum(spy.index.searchsorted(days), len(spy) - 1)
        dates = spy.index[position.min():]
        value = pd.Series(1000.0, index=dates)
        for (_, trade), at in zip(trades.iterrows(), position):
            close = with_live(str(trade["ticker"]), period)
            if close.empty:
                continue
            after = dates >= spy.index[at]
            sign = 1 if trade["side"] == "BUY" else -1
            worth = close.reindex(dates, method="ffill")
            value[after] += float(trade["cash_delta"]) + sign * float(trade["shares"]) * worth[after]
        both = pd.DataFrame({"My account": value, "SPY": 1000 * spy.loc[dates] / spy.loc[dates[0]]})
        a, b = st.columns(2)
        a.metric("My account", f"${both['My account'].iloc[-1]:,.2f}")
        b.metric("$1,000 in SPY", f"${both['SPY'].iloc[-1]:,.2f}")
        if len(both) > 1:
            st.line_chart(both)
        else:
            st.info("The chart starts on the next trading day.")

with tabs[7]:
    st.subheader("Friends leaderboard")
    st.caption("Everyone with an account can see usernames and account values here.")
    if st.button("Show standings"):
        with database().connect() as db:
            names = [row[0] for row in db.execute(text("select name from accounts")).fetchall()]
        standings = []
        for name in names:
            file = f"paper_trades:{name}"
            held_now = load_csv(file, ["ticker"])["ticker"].astype(str).unique()
            quotes = {t: download_prices(t, period) for t in held_now}
            cash, _, market_value, _ = portfolio_state(quotes, file)
            standings.append((name, cash + market_value))
        standings.sort(key=lambda row: row[1], reverse=True)
        st.dataframe(pd.DataFrame(
            [{"Rank": i, "Username": n, "Value": f"${v:,.2f}", "Gain or loss": f"{v / 1000 - 1:+.2%}"}
             for i, (n, v) in enumerate(standings, 1)]), hide_index=True, use_container_width=True)

POPULAR = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD", "NFLX", "AVGO",
           "JPM", "V", "WMT", "COST", "KO", "DIS", "F", "BA", "XOM", "JNJ",
           "PFE", "HD", "PLTR", "SPY", "QQQ", "BTC-USD", "ETH-USD"]

with tabs[8]:
    st.subheader("Most likely to rise")
    mine = load_csv(f"watchlist:{USER}", ["ticker"])["ticker"].astype(str).tolist()
    pool = list(dict.fromkeys(tickers + mine + POPULAR))
    order = st.radio("Rank by", ["Today", "Tomorrow", "5 days"], horizontal=True)
    if st.button(f"Scan {len(pool)} tickers (can take a minute)"):
        progress = st.progress(0.0)
        found = []
        for i, name in enumerate(pool):
            try:
                found.append({"Ticker": name,
                              "Today": today_odds(name, period, train_limit)[0],
                              "Tomorrow": model_odds(name, 1, period, train_limit),
                              "5 days": model_odds(name, 5, period, train_limit)})
            except Exception:
                pass  # one bad ticker should not stop the scan
            progress.progress((i + 1) / len(pool))
        progress.empty()
        st.session_state["scan"] = (found, datetime.now(timezone.utc))
    if "scan" in st.session_state:
        found, at = st.session_state["scan"]
        table = pd.DataFrame(found, columns=["Ticker", "Today", "Tomorrow", "5 days"])
        table = table.dropna(subset=[order]).sort_values(order, ascending=False).head(10)
        for column in ["Today", "Tomorrow", "5 days"]:
            table[column] = table[column].map(lambda p: "-" if pd.isna(p) else f"{p:.0%}")
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption(f"Top 10 from the scan at {at.astimezone(ZoneInfo('America/New_York')):%b %d, %I:%M %p} New York time. "
                   "The top of a ranked list often gets there by luck.")

def day_minutes():
    # Minutes since midnight in New York on a weekday, otherwise None.
    now = pd.Timestamp.now(tz="America/New_York")
    return None if now.weekday() >= 5 else now.hour * 60 + now.minute

def add_trade(ticker, side, shares, price):
    cols = ["timestamp", "ticker", "side", "shares", "price", "cash_delta"]
    trades = load_csv(TRADES_FILE, cols)
    delta = shares * price * (-1 if side == "BUY" else 1)
    trades.loc[len(trades)] = [datetime.now(timezone.utc).isoformat(), ticker, side, shares, price, delta]
    save_csv(trades, TRADES_FILE)

def auto_invest():
    minute = day_minutes()
    if minute is None or not 9 * 60 + 30 <= minute < 15 * 60 + 30:
        return "Auto invest works on market days from 9:30 a.m. to 3:30 p.m. New York time."
    cash = portfolio_state(prices)[0]
    if cash < 3:
        return "There is not enough cash left to invest."
    mine = load_csv(f"watchlist:{USER}", ["ticker"])["ticker"].astype(str).tolist()
    picks = []
    for name in dict.fromkeys(tickers + mine + POPULAR):
        if name.endswith("-USD"):
            continue
        try:
            chance = model_odds(name, 1, period, train_limit)
            price, fresh = quote(name)
        except Exception:
            continue
        if chance is not None and chance >= 0.55 and fresh:
            picks.append((chance, name))
    picks = sorted(picks, reverse=True)[:3]
    if not picks:
        return "Nothing reached 55% odds with a current price, so your cash was left alone."
    amount = math.floor(cash / len(picks) * 100) / 100
    quote.clear()
    bought = []
    for chance, name in picks:
        price, fresh = quote(name)
        if fresh:
            add_trade(name, "BUY", amount / price, price)
            bought.append(f"{name} (${amount:,.2f}, odds {chance:.0%})")
    return "Bought: " + ", ".join(bought) if bought else "Prices went out of date. Nothing was bought."

def average_cost(trades, ticker):
    shares, cost = 0.0, 0.0
    for _, t in trades[trades["ticker"] == ticker].iterrows():
        n = float(t["shares"])
        if t["side"] == "BUY":
            shares, cost = shares + n, cost + n * float(t["price"])
        elif shares > 0:
            cost *= max(shares - n, 0) / shares
            shares = max(shares - n, 0)
    return cost / shares if shares > 1e-9 else None

@st.fragment(run_every=60)
def sell_signals():
    _, holdings, _, trades = portfolio_state(prices)
    owned = {t: n for t, n in holdings.items() if n > 1e-9}
    if not owned:
        st.info("You do not own anything right now.")
    for t, n in owned.items():
        price, fresh = quote(t)
        cost = average_cost(trades, t)
        if price is None or cost is None:
            st.write(f"**{t}**: no price available.")
            continue
        change = price / cost - 1
        minute = day_minutes()
        if change <= -0.02:
            signal = "SELL: down 2% or more, limit the loss"
        elif change >= 0.02:
            signal = "SELL: up 2% or more, take the gain"
        elif not t.endswith("-USD") and minute is not None and 15 * 60 + 45 <= minute < 16 * 60:
            signal = "SELL: the market is about to close"
        else:
            signal = "HOLD"
        st.markdown(f"**{t}** {change:+.2%} since you bought. **{signal}**")
        if st.button(f"Sell all {t}", key=f"sell_{t}"):
            quote.clear()
            price, fresh = quote(t)
            if fresh:
                add_trade(t, "SELL", n, price)
                st.rerun()
            else:
                st.error("No up-to-date price, so nothing was sold.")

with tabs[9]:
    st.subheader("Auto invest (paper money)")
    if not st.session_state.get("unlocked"):
        entry = st.text_input("Enter the code", type="password", key="code")
        if entry == "4532":
            st.session_state["unlocked"] = True
            st.rerun()
        elif entry:
            st.error("Wrong code.")
    else:
        st.caption("Splits your remaining cash across up to 3 stocks with model odds of 55% or more. It can lose money.")
        if st.button("Invest my remaining cash"):
            with st.spinner("Looking for stocks..."):
                st.session_state["auto_result"] = auto_invest()
            st.rerun()
        if "auto_result" in st.session_state:
            st.write(st.session_state["auto_result"])
        st.markdown("### When to sell")
        sell_signals()
        st.caption("Updates every minute while the app is open. It does not sell for you.")
