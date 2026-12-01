import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),        # número de cierres descendentes consecutivos exigidos
    "k_atr": (0.3, 3.0, "float"),   # múltiplo de ATR que define el tramo como "vertical"
    "atr_n": (5, 30, "int"),        # periodo del ATR
    "vol_ratio": (0.4, 1.3, "float"),  # umbral relativo: volumen última barra < vol_ratio * mediana
    "hold_max": (3, 25, "int"),     # barras máximas en posición antes de salir por tiempo
}


def indicators(df, n_down, k_atr, atr_n, vol_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Cierre descendente respecto a la barra previa (0/1), sin mirar al futuro.
    decreasing = (close.diff() < 0).astype(float)
    # Cuenta de cuántas de las últimas n_down "barras descendentes" se cumplen.
    down_streak = decreasing.rolling(n_down, min_periods=n_down).sum()

    # Retorno acumulado del tramo de n_down pasos hacia atrás (en unidades de precio).
    seq_return = close - close.shift(n_down)
    seq_return_threshold = -k_atr * atr

    # Mediana de volumen de tics de la propia secuencia (incluye la barra actual).
    vol_median = volume.rolling(n_down, min_periods=n_down).median()
    vol_ratio_value = volume / vol_median

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["down_streak"] = down_streak
    out["seq_return"] = seq_return
    out["seq_return_threshold"] = seq_return_threshold
    out["vol_median"] = vol_median
    out["vol_ratio_value"] = vol_ratio_value
    return out


def generate_signals(df, n_down, k_atr, atr_n, vol_ratio, hold_max):
    ind = indicators(df, n_down, k_atr, atr_n, vol_ratio, hold_max)

    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    n = len(df)

    down_streak = ind["down_streak"].to_numpy(dtype=float)
    seq_return = ind["seq_return"].to_numpy(dtype=float)
    seq_thresh = ind["seq_return_threshold"].to_numpy(dtype=float)
    vol_ratio_value = ind["vol_ratio_value"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)

    valid = ~np.isnan(atr) & ~np.isnan(seq_return) & ~np.isnan(vol_ratio_value) & ~np.isnan(down_streak)

    # (1) secuencia de n_down cierres descendentes
    cond_streak = down_streak == n_down
    # (2) tramo vertical: retorno del tramo por debajo de -k_atr * ATR
    cond_vertical = seq_return < seq_thresh
    # (3) agotamiento: volumen de la última barra por debajo del umbral relativo a la mediana propia
    cond_exhaustion = vol_ratio_value < vol_ratio

    cond = valid & cond_streak & cond_vertical & cond_exhaustion

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close[i] > entry_high
            hit_stop = close[i] < stop_level
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                stop_level = np.nan
                bars_held = 0

        if (not in_position) and cond[i]:
            entries[i] = True
            in_position = True
            entry_high = high[i]
            stop_level = low[i] - 0.5 * atr[i]
            bars_held = 0

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )