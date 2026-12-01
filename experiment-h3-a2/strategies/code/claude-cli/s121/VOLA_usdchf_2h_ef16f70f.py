import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),                # ventana para TR medio, desplazamiento y MA de salida
    "lookback": (50, 300, "int"),        # ventana histórica para el percentil de expansión
    "exp_pct": (0.5, 0.95, "float"),     # percentil de expansión de rango exigido
    "eff_max": (0.1, 0.6, "float"),      # eficiencia máxima del desplazamiento vs. rango recorrido
    "hold_max": (5, 60, "int"),          # barras máximas en posición
}


def indicators(df, n, lookback, exp_pct, eff_max, hold_max):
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

    rango_medio = tr.rolling(n, min_periods=n).mean()

    despl = (close - close.shift(n)).abs()

    denom = rango_medio * n
    eff_ratio = despl / denom.replace(0.0, np.nan)

    expansion_threshold = rango_medio.rolling(lookback, min_periods=lookback).quantile(exp_pct)

    ma_n = close.rolling(n, min_periods=n).mean()

    bar_range = (high - low).replace(0.0, np.nan)
    pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "tr": tr,
            "rango_medio": rango_medio,
            "despl": despl,
            "eff_ratio": eff_ratio,
            "expansion_threshold": expansion_threshold,
            "ma_n": ma_n,
            "pos_in_range": pos_in_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, lookback, exp_pct, eff_max, hold_max):
    ind = indicators(df, n, lookback, exp_pct, eff_max, hold_max)

    raw_entry = (
        (ind["rango_medio"] > ind["expansion_threshold"])
        & (ind["eff_ratio"] < eff_max)
        & (ind["pos_in_range"] < (1.0 / 3.0))
    ).fillna(False)

    exit_by_ma = (df["close"] > ind["ma_n"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1

    raw_entry_vals = raw_entry.to_numpy()
    exit_ma_vals = exit_by_ma.to_numpy()
    n_bars = len(df)

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_i = i
        else:
            held = i - entry_i
            if exit_ma_vals[i] or held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_i = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits