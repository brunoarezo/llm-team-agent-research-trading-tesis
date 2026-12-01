import pandas as pd
import numpy as np

PARAM_SPACE = {
    "f": (0.10, 0.40, "float"),
    "hold": (8, 25, "int"),
    "n_rango": (20, 50, "int"),
}


def indicators(df, f, hold, n_rango):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR de las 20 barras ANTERIORES a t (no incluye la barra actual)
    atr20 = tr.rolling(20).mean().shift(1)

    # Rango establecido por las N barras cerradas que terminan en t-1
    H_N = high.rolling(n_rango).max().shift(1)
    L_N = low.rolling(n_rango).min().shift(1)
    rng = H_N - L_N

    valid = rng >= (0.1 * atr20)
    pos = (close - L_N) / rng
    pos = pos.where(valid & rng.notna() & (rng > 0))

    long_trend = close > close.shift(120)

    out = pd.DataFrame(index=df.index)
    out["H_N"] = H_N
    out["L_N"] = L_N
    out["atr20"] = atr20
    out["pos"] = pos
    out["long_trend"] = long_trend.astype(float)
    return out


def generate_signals(df, f, hold, n_rango):
    ind = indicators(df, f, hold, n_rango)
    pos = ind["pos"]
    atr20 = ind["atr20"]
    long_trend = df["close"] > df["close"].shift(120)
    pos_prev = pos.shift(1)

    cross_down = (pos <= f) & (pos_prev > f)
    signal_raw = (cross_down & long_trend).fillna(False)

    n = len(df)
    close_vals = df["close"].to_numpy(dtype=float)
    atr_vals = atr20.to_numpy(dtype=float)
    pos_vals = pos.to_numpy(dtype=float)
    sig_vals = signal_raw.to_numpy(dtype=bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            p = pos_vals[i]
            if not np.isnan(p) and p >= 0.50:
                exit_now = True

            if bars_in_trade >= hold:
                exit_now = True

            a = atr_vals[i]
            if not np.isnan(a) and close_vals[i] < (entry_price - 2.5 * a):
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if sig_vals[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits