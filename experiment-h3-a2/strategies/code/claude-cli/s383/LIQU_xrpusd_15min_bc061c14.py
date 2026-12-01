import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (40, 150, "int"),
    "k": (1.5, 4.0, "float"),
    "v": (1.2, 4.0, "float"),
    "n_s": (6, 24, "int"),
    "h": (4, 20, "int"),
}


def indicators(df, n, k, v, n_s, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # desviacion tipica de retornos de las ultimas n barras (sin incluir la actual de forma adelantada)
    ret_std = ret.rolling(window=n, min_periods=n).std()

    # media de volumen de las ultimas n barras
    vol_mean = volume.rolling(window=n, min_periods=n).mean()
    vol_ratio = volume / vol_mean

    # posicion del cierre dentro del rango de la barra
    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    # mediana del rango (usamos punto medio high-low) de las n_s barras previas,
    # excluyendo la barra actual para no usar informacion futura respecto a la entrada
    mid = (high + low) / 2.0
    median_prev_mid = mid.shift(1).rolling(window=n_s, min_periods=n_s).median()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["median_prev_mid"] = median_prev_mid
    out["threshold_ret"] = -k * ret_std
    out["threshold_vol"] = v
    return out


def generate_signals(df, n, k, v, n_s, h):
    ind = indicators(df, n, k, v, n_s, h)

    close = df["close"]

    cond_ret = ind["ret"] <= ind["threshold_ret"]
    cond_vol = ind["vol_ratio"] >= v
    cond_pos = ind["close_pos"] <= (1.0 / 3.0)

    entries = (cond_ret & cond_vol & cond_pos).fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    median_vals = ind["median_prev_mid"].values
    close_vals = close.values

    for i in entry_idx:
        target = median_vals[i]
        if np.isnan(target):
            # sin referencia valida, salir solo por tiempo
            exit_i = min(i + h, n_bars - 1)
            exits.iloc[exit_i] = True
            continue

        exit_i = None
        max_j = min(i + h, n_bars - 1)
        for j in range(i + 1, max_j + 1):
            if close_vals[j] >= target:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_j
        exits.iloc[exit_i] = True

    return entries, exits