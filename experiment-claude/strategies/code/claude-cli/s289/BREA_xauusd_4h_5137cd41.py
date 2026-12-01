import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (40, 80, "int"),
    "n_salida": (15, 25, "int"),
    "n_filtro": (30, 120, "int"),
    "atr_mult": (2.0, 5.0, "float"),
}


def indicators(df, n_entrada, n_salida, n_filtro, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_entry = high.shift(1).rolling(n_entrada).max()
    donchian_low_exit = low.shift(1).rolling(n_salida).min()
    sma_filtro = close.rolling(n_filtro).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_filtro"] = sma_filtro
    out["atr"] = atr
    out["stop_dist"] = atr * atr_mult
    return out


def generate_signals(df, n_entrada, n_salida, n_filtro, atr_mult):
    ind = indicators(df, n_entrada, n_salida, n_filtro, atr_mult)
    close = df["close"]

    breakout = close > ind["donchian_high_entry"]
    trend_ok = close > ind["sma_filtro"]
    entries = (breakout & trend_ok).fillna(False)

    channel_exit = (close < ind["donchian_low_exit"]).fillna(False)

    n = len(df)
    stop_hit = np.zeros(n, dtype=bool)
    in_position = False
    stop_level = np.nan
    close_vals = close.values
    entry_vals = entries.values
    stop_dist_vals = ind["stop_dist"].values
    channel_exit_vals = channel_exit.values

    for i in range(n):
        if in_position:
            if not np.isnan(stop_level) and close_vals[i] < stop_level:
                stop_hit[i] = True
                in_position = False
            elif channel_exit_vals[i]:
                in_position = False
        if not in_position and entry_vals[i]:
            in_position = True
            sd = stop_dist_vals[i]
            stop_level = close_vals[i] - sd if not np.isnan(sd) else np.nan

    stop_exit = pd.Series(stop_hit, index=df.index)
    exits = (channel_exit | stop_exit).fillna(False)

    return entries, exits