import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (10, 40, "int"),
    "n_tendencia": (100, 300, "int"),
    "n_salida": (5, 25, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, n_donchian, n_tendencia, n_salida, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(n_donchian).max().shift(1)
    donchian_low_exit = low.rolling(n_salida).min().shift(1)
    sma_tendencia = close.rolling(n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["atr_stop_dist"] = atr * atr_mult
    return out


def generate_signals(df, n_donchian, n_tendencia, n_salida, atr_mult):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_donchian, n_tendencia, n_salida, atr_mult)
    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    sma_tendencia = ind["sma_tendencia"]
    atr = ind["atr"]

    entries = (close > donchian_high) & (close > sma_tendencia)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_since_entry = -np.inf

    close_vals = close.values
    low_vals = low.values
    donchian_low_exit_vals = donchian_low_exit.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            if close_vals[i] > max_since_entry:
                max_since_entry = close_vals[i]

            stop_price = max_since_entry - atr_mult * atr_vals[i] if not np.isnan(atr_vals[i]) else np.nan
            exit_signal = False

            if not np.isnan(donchian_low_exit_vals[i]) and low_vals[i] < donchian_low_exit_vals[i]:
                exit_signal = True
            if not np.isnan(stop_price) and close_vals[i] < stop_price:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                max_since_entry = -np.inf
        else:
            if entries_vals[i]:
                in_position = True
                max_since_entry = close_vals[i]

    return entries, exits