import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_n": (5, 30, "int"),
    "squeeze_pct": (0.05, 0.50, "float"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 150, "int"),
}

_LOOKBACK = 500  # ventana fija para estimar la distribución del rango normalizado


def indicators(df, squeeze_n, squeeze_pct, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango normalizado por barra
    range_norm = (high - low) / close

    # Media móvil del rango normalizado sobre las últimas squeeze_n barras
    range_mean = range_norm.rolling(window=squeeze_n, min_periods=squeeze_n).mean()

    # Percentil squeeze_pct de range_mean calculado sobre las últimas _LOOKBACK
    # barras (ventana causal: solo usa datos hasta la barra actual, inclusive)
    min_p = max(squeeze_n * 2, 20)
    squeeze_threshold = range_mean.rolling(
        window=_LOOKBACK, min_periods=min_p
    ).quantile(squeeze_pct)

    # Estado de compresión: 1.0 si estamos en squeeze, 0.0 si no
    squeeze_flag = (range_mean < squeeze_threshold).astype(float)

    # Nivel de ruptura: máximo de las últimas squeeze_n barras, sin incluir la
    # barra actual (evita comparar el cierre contra su propio máximo)
    breakout_level = high.rolling(window=squeeze_n, min_periods=squeeze_n).max().shift(1)

    # Media móvil de salida
    exit_ma = close.rolling(window=exit_n, min_periods=exit_n).mean()

    out = pd.DataFrame(index=df.index)
    out["range_norm"] = range_norm
    out["range_mean"] = range_mean
    out["squeeze_threshold"] = squeeze_threshold
    out["squeeze_flag"] = squeeze_flag
    out["breakout_level"] = breakout_level
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, squeeze_n, squeeze_pct, exit_n, hold_max):
    ind = indicators(df, squeeze_n, squeeze_pct, exit_n, hold_max)

    close = df["close"]

    # Compresión vigente en la barra anterior (evita usar el máximo de la
    # propia barra de ruptura dentro de la condición de squeeze)
    squeeze_prior = ind["squeeze_flag"].shift(1).fillna(0.0) > 0.5

    raw_entry = squeeze_prior & (close > ind["breakout_level"])
    raw_entry = raw_entry.fillna(False)

    exit_condition = (close < ind["exit_ma"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    raw_entry_vals = raw_entry.to_numpy()
    exit_cond_vals = exit_condition.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_cond_vals[i] or bars_in_position >= hold_max:
                exits_vals[i] = True
                in_position = False

    entries[:] = entries_vals
    exits[:] = exits_vals

    return entries, exits