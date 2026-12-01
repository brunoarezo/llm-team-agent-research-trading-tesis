import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (50, 300, "int"),
    "k": (2, 12, "int"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_trend, k, hold_max):
    close = df["close"]
    low = df["low"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()
    close_k_ago = close.shift(k)

    # minimo de las k barras cerradas previas a la actual (no incluye la actual)
    low_min_prev_k = low.shift(1).rolling(k, min_periods=k).min()
    # maximo de las k barras cerradas previas a la actual (usado tambien como
    # referencia de recuperacion respecto a la ventana previa a la entrada)
    close_max_prev_k = close.shift(1).rolling(k, min_periods=k).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["close_k_ago"] = close_k_ago
    out["low_min_prev_k"] = low_min_prev_k
    out["close_max_prev_k"] = close_max_prev_k
    out["trend_up"] = (close > sma_trend).astype(float)
    out["pullback"] = (close < close_k_ago).astype(float)
    out["extension"] = (low < low_min_prev_k).astype(float)
    return out


def generate_signals(df, n_trend, k, hold_max):
    close = df["close"]
    low = df["low"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()
    close_k_ago = close.shift(k)
    low_min_prev_k = low.shift(1).rolling(k, min_periods=k).min()

    trend_up = close > sma_trend
    pullback = close < close_k_ago
    extension = low < low_min_prev_k

    raw_entry = (trend_up & pullback & extension).fillna(False)
    # la entrada opera en la apertura de la barra siguiente: se dispara sobre
    # la barra ya cerrada que cumplio la condicion
    entries = raw_entry

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    sma_vals = sma_trend.to_numpy()
    entry_flags = entries.to_numpy()

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            broke_trend = not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            recovered = (
                not np.isnan(recovery_level) and close_vals[i] > recovery_level
            )
            timed_out = bars_held >= hold_max
            if broke_trend or recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan
                continue

        if (not in_position) and entry_flags[i]:
            in_position = True
            entry_idx = i
            # maximo de las k barras previas a la entrada (incluida la propia
            # barra de señal), usado como nivel de recuperacion del retroceso
            start = max(0, i - k + 1)
            recovery_level = np.max(close_vals[start : i + 1])

    return entries, exits