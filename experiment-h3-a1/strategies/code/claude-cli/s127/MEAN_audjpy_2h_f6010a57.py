import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (2, 8, "int"),
    "vol_win": (60, 250, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "tp_mult": (0.3, 2.0, "float"),
    "hold_bars": (3, 30, "int"),
}

_MA_WIN = 250
_MA_MULT = 0.90


def indicators(df, lookback, vol_win, z_entry, tp_mult, hold_bars):
    close = df["close"]

    r_n = close / close.shift(lookback) - 1.0

    sigma = r_n.rolling(window=vol_win, min_periods=vol_win).std()
    sigma = sigma.shift(1)  # sigma usada en t estimada solo con datos hasta t-1

    ma_struct = close.rolling(window=_MA_WIN, min_periods=_MA_WIN).mean()
    struct_ratio = close / ma_struct  # > _MA_MULT => no hay colapso estructural

    threshold = -z_entry * sigma

    out = pd.DataFrame(index=df.index)
    out["r_n"] = r_n
    out["sigma"] = sigma
    out["threshold"] = threshold
    out["ma_struct"] = ma_struct
    out["struct_ratio"] = struct_ratio
    return out


def generate_signals(df, lookback, vol_win, z_entry, tp_mult, hold_bars):
    ind = indicators(df, lookback, vol_win, z_entry, tp_mult, hold_bars)
    close = df["close"]
    open_ = df["open"]

    # Toda la información usada para decidir en la barra t proviene de la
    # barra t-1 ya cerrada; la ejecución de la entrada ocurre en la apertura
    # de la barra t.
    r_n_closed = ind["r_n"].shift(1)
    sigma_closed = ind["sigma"].shift(1)
    threshold_closed = ind["threshold"].shift(1)
    struct_ratio_closed = ind["struct_ratio"].shift(1)

    raw_signal = (
        (r_n_closed < threshold_closed)
        & (struct_ratio_closed > _MA_MULT)
        & r_n_closed.notna()
        & sigma_closed.notna()
        & struct_ratio_closed.notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_signal_vals = raw_signal.to_numpy()
    close_vals = close.to_numpy()
    open_vals = open_.to_numpy()
    sigma_closed_vals = sigma_closed.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_sigma = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            tp_price = entry_price * (1.0 + tp_mult * entry_sigma)
            hit_tp = close_vals[i] >= tp_price
            hit_time = bars_in_trade >= hold_bars
            if hit_tp or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_sigma = np.nan
                bars_in_trade = 0
        else:
            if raw_signal_vals[i] and not math.isnan(sigma_closed_vals[i]):
                entries[i] = True
                in_position = True
                entry_price = open_vals[i]
                entry_sigma = sigma_closed_vals[i]
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s