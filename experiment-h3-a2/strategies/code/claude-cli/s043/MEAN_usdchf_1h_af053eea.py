import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "asia_ini": (0, 6, "int"),
    "asia_len": (4, 10, "int"),
    "n_down": (2, 6, "int"),
    "k": (0.3, 2.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def _asia_window_mask(index, asia_ini, asia_len):
    hours = index.hour
    asia_ini = int(asia_ini) % 24
    end = (asia_ini + asia_len) % 24
    if asia_ini < end:
        return (hours >= asia_ini) & (hours < end)
    else:
        # ventana cruza medianoche UTC
        return (hours >= asia_ini) | (hours < end)


def indicators(df, asia_ini, asia_len, n_down, k, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ret = close.pct_change()
    vol100 = ret.rolling(100, min_periods=100).std()

    bar_down = (close < open_).astype(float)
    # cuántas de las últimas n_down barras cerraron a la baja (usa solo pasado/actual)
    down_count = bar_down.rolling(n_down, min_periods=n_down).sum()
    all_down = (down_count == n_down).astype(float)

    # retorno acumulado de las últimas n_down barras (cierre actual vs apertura de hace n_down-1 barras)
    cum_ret = close / close.shift(n_down) - 1.0

    in_asia = pd.Series(_asia_window_mask(df.index, asia_ini, asia_len), index=df.index).astype(float)

    threshold = -k * vol100

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol100"] = vol100
    out["down_count"] = down_count
    out["all_down"] = all_down
    out["cum_ret"] = cum_ret
    out["threshold"] = threshold
    out["in_asia"] = in_asia
    # nivel máximo de las n_down barras que originan la señal (para gestionar salida)
    out["high_n_down"] = df["high"].rolling(n_down, min_periods=n_down).max()
    return out


def generate_signals(df, asia_ini, asia_len, n_down, k, hold_bars):
    ind = indicators(df, asia_ini, asia_len, n_down, k, hold_bars)

    valid = ind["vol100"].notna() & ind["cum_ret"].notna() & ind["high_n_down"].notna()

    entry_cond = (
        (ind["in_asia"] > 0.5)
        & (ind["all_down"] > 0.5)
        & (ind["cum_ret"] < ind["threshold"])
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high_n_down = ind["high_n_down"].values
    entry_cond_vals = entry_cond.values

    in_position = False
    exit_bar_idx = -1
    exit_level = np.inf

    for i in range(n):
        if in_position:
            hit_target = close[i] > exit_level
            hit_time = i >= exit_bar_idx
            if hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entry_cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            exit_bar_idx = i + hold_bars
            exit_level = high_n_down[i]

    return entries, exits