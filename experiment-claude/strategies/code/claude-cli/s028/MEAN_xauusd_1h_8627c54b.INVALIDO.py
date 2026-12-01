import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (100, 300, "int"),
    "rsi_period": (7, 25, "int"),
    "rsi_entry": (15.0, 40.0, "float"),
    "expansion_mult": (1.0, 2.5, "float"),
    "max_hold_bars": (5, 40, "int"),
}

ATR_PERIOD = 24
RSI_EXIT = 55.0
ATR_STOP_MULT = 2.0
SESSION_START_HOUR = 7
SESSION_END_HOUR = 15


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def _atr(high, low, close, period):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def indicators(df, ma_period, rsi_period, rsi_entry, expansion_mult, max_hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_period, min_periods=ma_period).mean()
    rsi = _rsi(close, rsi_period)
    atr = _atr(high, low, close, ATR_PERIOD)
    bar_range = high - low
    hour = df.index.hour
    in_session = pd.Series(
        (hour >= SESSION_START_HOUR) & (hour < SESSION_END_HOUR),
        index=df.index,
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["rsi"] = rsi
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_vs_atr"] = bar_range / atr.replace(0.0, np.nan)
    out["in_session"] = in_session.astype(float)
    out["above_regime"] = (close > ma).astype(float)
    return out


def generate_signals(df, ma_period, rsi_period, rsi_entry, expansion_mult, max_hold_bars):
    ind = indicators(df, ma_period, rsi_period, rsi_entry, expansion_mult, max_hold_bars)
    close = df["close"]

    regime_ok = close > ind["ma"]
    session_ok = ind["in_session"] > 0.5
    rsi_drop = ind["rsi"] < rsi_entry
    expansion_ok = ind["bar_range"] > (expansion_mult * ind["atr"])

    entries = (regime_ok & session_ok & rsi_drop & expansion_ok).fillna(False)

    rsi_recover = ind["rsi"] > RSI_EXIT
    regime_broken = ~regime_ok

    # Bars-desde-entrada y nivel de stop, calculados de forma causal:
    # cada grupo de trade arranca justo en la barra de entrada, cuyo valor
    # ya es conocido en ese instante (sin usar datos futuros).
    trade_id = entries.cumsum()
    bars_in_trade = trade_id.groupby(trade_id).cumcount()
    has_open_trade = trade_id > 0

    entry_close = close.where(entries)
    entry_atr = ind["atr"].where(entries)
    entry_price = entry_close.groupby(trade_id).transform("first")
    entry_atr_level = entry_atr.groupby(trade_id).transform("first")

    stop_level = entry_price - (ATR_STOP_MULT * entry_atr_level)
    stop_hit = has_open_trade & (close <= stop_level)
    time_stop = has_open_trade & (bars_in_trade >= max_hold_bars)

    exits = (rsi_recover | regime_broken | stop_hit | time_stop) & has_open_trade
    exits = exits.fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits