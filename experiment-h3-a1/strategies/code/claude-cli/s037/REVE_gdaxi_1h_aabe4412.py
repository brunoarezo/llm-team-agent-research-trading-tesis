import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (80, 400, "int"),
    "n_corta": (10, 60, "int"),
    "n_vol": (10, 60, "int"),
    "k": (1.0, 4.0, "float"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, n_tend, n_corta, n_vol, k, hold_bars):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    sma_tend = close.rolling(n_tend).mean()
    sma_corta = close.rolling(n_corta).mean()

    ret = close.pct_change()
    vol = ret.rolling(n_vol).std()

    z = (close - sma_corta) / (vol * close)

    prev_open = open_
    prev_close = close
    prev_low = low.shift(1)

    confirm_up = (prev_close > prev_open) | (prev_close > prev_low)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_tend"] = sma_tend
    out["sma_corta"] = sma_corta
    out["z"] = z
    out["confirm_up"] = confirm_up.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, n_tend, n_corta, n_vol, k, hold_bars):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    sma_tend = close.rolling(n_tend).mean()
    sma_corta = close.rolling(n_corta).mean()

    ret = close.pct_change()
    vol = ret.rolling(n_vol).std()
    z = (close - sma_corta) / (vol * close)

    prev_low = low.shift(1)
    confirm_up = (close > open_) | (close > prev_low)

    regime_up = close > sma_tend
    oversold = z < -k

    raw_entry = regime_up & oversold & confirm_up
    entries = raw_entry.shift(1).fillna(False).astype(bool)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n_vol).mean()

    stop_atr = 1.5
    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_corta_arr = sma_corta.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_arr[i]
            sc = sma_corta_arr[i]
            stop_level = entry_price - stop_atr * entry_atr

            exit_now = False
            if not np.isnan(sc) and c > sc:
                exit_now = True
            elif bars_in_trade >= hold_bars:
                exit_now = True
            elif not np.isnan(entry_atr) and c < stop_level:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits