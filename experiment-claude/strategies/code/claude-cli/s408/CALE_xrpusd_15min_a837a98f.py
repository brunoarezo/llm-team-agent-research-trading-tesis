import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "q_vol": (0.1, 0.5, "float"),
    "n_vol": (48, 400, "int"),
    "p_rango": (0.05, 0.4, "float"),
    "n_rango": (48, 400, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, q_vol, n_vol, p_rango, n_rango, hold_bars):
    close = df["close"]
    volume = df["volume"]

    vol_quantile = volume.rolling(n_vol, min_periods=n_vol).quantile(q_vol)
    close_quantile = close.rolling(n_rango, min_periods=n_rango).quantile(p_rango)
    close_median = close.rolling(n_rango, min_periods=n_rango).median()

    is_weekend = df.index.dayofweek.isin([5, 6])
    is_weekend = pd.Series(is_weekend, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["volume"] = volume
    out["vol_quantile_threshold"] = vol_quantile
    out["close"] = close
    out["close_quantile_threshold"] = close_quantile
    out["close_median"] = close_median
    out["is_weekend"] = is_weekend.astype(float)

    return out


def generate_signals(df, q_vol, n_vol, p_rango, n_rango, hold_bars):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    vol_quantile = volume.rolling(n_vol, min_periods=n_vol).quantile(q_vol)
    close_quantile = close.rolling(n_rango, min_periods=n_rango).quantile(p_rango)
    close_median = close.rolling(n_rango, min_periods=n_rango).median()

    is_weekend = pd.Series(df.index.dayofweek, index=df.index).isin([5, 6])

    # Condición evaluada sobre la barra cerrada t, usando solo datos hasta t
    # (los rolling de pandas ya incluyen la barra actual en la ventana, por lo
    # que no hay fuga de información futura).
    condition_t = (
        is_weekend
        & (volume < vol_quantile)
        & (close < close_quantile)
    )
    condition_t = condition_t.fillna(False)

    # Entrada en la apertura de t+1: desplazamos la condición una barra hacia
    # adelante usando shift(1) (solo pasado -> presente, permitido).
    entries = condition_t.shift(1).fillna(False).astype(bool)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    close_median_arr = close_median.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            median_val = close_median_arr[i]
            hit_median = (not math.isnan(median_val)) and (close_arr[i] > median_val)
            if bars_in_trade >= hold_bars or hit_median:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

        if entries_arr[i] and not in_position:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits