import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 12, "int"),
    "k_atr": (0.2, 3.0, "float"),
    "lookback": (5, 40, "int"),
    "n_salida": (2, 20, "int"),
    "session_close_hour": (12, 22, "int"),
}


def indicators(df, n_barras, k_atr, lookback, n_salida, session_close_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(lookback, min_periods=lookback).mean()

    # Retorno en unidades de precio (no porcentual), para poder compararlo
    # directamente contra k_atr * ATR, que también está en unidades de precio.
    price_change = close - close.shift(n_barras)

    vol_ma = volume.rolling(lookback, min_periods=lookback).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    is_session_close = (hour == session_close_hour).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "price_change": price_change,
            "threshold": k_atr * atr,
            "volume": volume,
            "vol_ma": vol_ma,
            "is_session_close": is_session_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_barras, k_atr, lookback, n_salida, session_close_hour):
    ind = indicators(df, n_barras, k_atr, lookback, n_salida, session_close_hour)

    hour = pd.Series(df.index.hour, index=df.index)
    session_mask = hour == session_close_hour
    momentum_up = ind["price_change"] > 0
    strong_move = ind["price_change"] > ind["threshold"]
    vol_confirm = ind["volume"] > ind["vol_ma"]

    entries_raw = (session_mask & momentum_up & strong_move & vol_confirm).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low_vals = df["low"].to_numpy()
    entries_vals = entries_raw.to_numpy()

    in_position = False
    bars_in_trade = 0
    entry_low = -np.inf

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = low_vals[i] < entry_low
            time_hit = bars_in_trade >= n_salida
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_low = -np.inf
                continue

        if (not in_position) and entries_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            entry_low = low_vals[i]

    return entries, exits