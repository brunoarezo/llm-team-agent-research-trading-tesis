import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (50, 250, "int"),
    "n_corta": (5, 30, "int"),
    "n_atr": (5, 30, "int"),
    "f_atr": (0.5, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_larga, n_corta, n_atr, f_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()
    rolling_max_corto = close.rolling(window=n_corta, min_periods=n_corta).max()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=n_atr, min_periods=n_atr).mean()

    retroceso_umbral = rolling_max_corto - f_atr * atr

    out = pd.DataFrame(
        {
            "media_larga": media_larga,
            "rolling_max_corto": rolling_max_corto,
            "atr": atr,
            "retroceso_umbral": retroceso_umbral,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_larga, n_corta, n_atr, f_atr, hold_max):
    ind = indicators(df, n_larga, n_corta, n_atr, f_atr, hold_max)
    close = df["close"]

    close_v = close.values
    media_v = ind["media_larga"].values
    umbral_v = ind["retroceso_umbral"].values
    max_corto_v = ind["rolling_max_corto"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target = np.nan

    for i in range(n):
        c = close_v[i]

        if not in_position:
            m = media_v[i]
            u = umbral_v[i]
            if not np.isnan(m) and not np.isnan(u):
                tendencia_ok = c > m
                retroceso_ok = c <= u
                if tendencia_ok and retroceso_ok:
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                    target = max_corto_v[i]
        else:
            m = media_v[i]
            salida = False

            if not np.isnan(target) and c >= target:
                salida = True
            elif not np.isnan(m) and c < m:
                salida = True
            elif (i - entry_idx) >= hold_max:
                salida = True

            if salida:
                exits[i] = True
                in_position = False
                entry_idx = -1
                target = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s