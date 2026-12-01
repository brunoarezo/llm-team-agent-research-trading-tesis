import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),        # ventana de la media/desviacion de referencia
    "k": (1.0, 4.0, "float"),    # numero de desviaciones para el umbral de sobreextension
    "atr_n": (5, 30, "int"),     # ventana del ATR
    "exp_k": (1.0, 3.0, "float"),# multiplo del ATR que debe superar el rango de la barra (firma de ejecucion forzada)
    "stop_k": (1.0, 6.0, "float"),# multiplo del ATR para el stop de invalidacion
}

# Constantes fijas de la idea (no son parametros libres: ya usamos los 5 permitidos)
_HOUR_INI = 23     # inicio ventana asiatica UTC
_HOUR_FIN = 6       # fin ventana asiatica UTC (inclusive)
_HOUR_SALIDA = 8    # apertura europea UTC
_HOLD_MAX = 24      # barras maximas (horas) en posicion


def indicators(df, n, k, atr_n, exp_k, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    m = close.rolling(window=n, min_periods=n).mean()
    s = close.rolling(window=n, min_periods=n).std(ddof=0)

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    lower_band = m - k * s

    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "mean": m,
            "std": s,
            "true_range": true_range,
            "atr": atr,
            "lower_band": lower_band,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, atr_n, exp_k, stop_k):
    ind = indicators(df, n, k, atr_n, exp_k, stop_k)

    close = df["close"].to_numpy(dtype=float)
    m = ind["mean"].to_numpy(dtype=float)
    tr = ind["true_range"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)
    lower_band = ind["lower_band"].to_numpy(dtype=float)
    hour = ind["hour"].to_numpy(dtype=float)

    n_bars = len(df)

    valid = ~np.isnan(m) & ~np.isnan(atr) & ~np.isnan(lower_band) & ~np.isnan(tr)

    # ventana asiatica que cruza medianoche: hora >= 23 o hora <= 6
    session_mask = (hour >= _HOUR_INI) | (hour <= _HOUR_FIN)

    raw_entry = (
        valid
        & session_mask
        & (close < lower_band)
        & (tr > exp_k * atr)
    )

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n_bars):
        if in_position:
            cond_mean = close[i] >= m[i] if not np.isnan(m[i]) else False
            cond_hour = hour[i] >= _HOUR_SALIDA
            cond_hold = (i - entry_idx) >= _HOLD_MAX
            cond_stop = (
                (not np.isnan(atr[i]))
                and close[i] < (entry_price - stop_k * atr[i])
            )

            if cond_mean or cond_hour or cond_hold or cond_stop:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i

    entries_series = pd.Series(entries, index=df.index)
    exits_series = pd.Series(exits, index=df.index)

    return entries_series, exits_series