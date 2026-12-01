import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (50, 150, "int"),      # ventana de la mediana de TR (barras cerradas)
    "u": (1.5, 4.0, "float"),          # múltiplo de TR/mediana(TR) para disparar entrada
    "q_frac": (0.1, 0.4, "float"),     # fracción del rango que define "cierre en la parte baja"
    "p": (3, 12, "int"),               # barras máximas en posición
    "f": (0.1, 1.5, "float"),          # fracción del rango de la barra de entrada usada como stop
}


def indicators(df, lookback, u, q_frac, p, f):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # mediana de las últimas `lookback` barras CERRADAS, excluyendo la actual
    median_tr = tr.rolling(window=lookback, min_periods=lookback).median().shift(1)

    r = tr / median_tr

    rng = (high - low)
    rng_safe = rng.where(rng != 0, np.nan)
    close_pos = (close - low) / rng_safe

    bar_return = close - open_

    out = pd.DataFrame(
        {
            "TR": tr,
            "median_TR": median_tr,
            "r": r,
            "close_pos": close_pos,
            "bar_return": bar_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, u, q_frac, p, f):
    ind = indicators(df, lookback, u, q_frac, p, f)

    r_vals = ind["r"].to_numpy(copy=True)
    cp_vals = ind["close_pos"].to_numpy(copy=True)
    br_vals = ind["bar_return"].to_numpy(copy=True)

    high = df["high"].to_numpy(copy=True)
    low = df["low"].to_numpy(copy=True)
    close = df["close"].to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_mid = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if close[i] < stop_level:
                exit_now = True
            elif close[i] >= entry_mid:
                exit_now = True
            elif bars_held >= p:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
        else:
            r_i = r_vals[i]
            cp_i = cp_vals[i]
            br_i = br_vals[i]

            cond = (
                r_i > u
                and cp_i < q_frac
                and br_i < 0
                and not np.isnan(r_i)
                and not np.isnan(cp_i)
            )

            if cond:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_high = high[i]
                entry_low = low[i]
                entry_range = entry_high - entry_low
                entry_mid = (entry_high + entry_low) / 2.0
                stop_level = entry_low - f * entry_range

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s