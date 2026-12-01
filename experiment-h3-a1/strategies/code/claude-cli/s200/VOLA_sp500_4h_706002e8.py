import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (10, 40, "int"),          # ventana para SMA y desviación (banda de reversión)
    "k": (1.0, 3.5, "float"),      # multiplicador de desviación para la banda inferior
    "N": (20, 120, "int"),         # ventana de lookback para el percentil de volumen (tics)
    "p": (50.0, 95.0, "float"),    # percentil de volumen que define "clímax de actividad"
    "hold_max": (5, 40, "int"),    # barras máximas en posición antes de salida forzada
}


def indicators(df, n, k, N, p, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(n).mean()
    std = close.rolling(n).std()
    lower_band = sma - k * std

    ret = close.pct_change()

    # Percentil móvil del volumen de tics: usa solo datos hasta la barra actual (incluida),
    # nunca futuros. quantile() con q en [0,1].
    vol_threshold = volume.rolling(N).quantile(p / 100.0)

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "lower_band": lower_band,
            "ret": ret,
            "volume": volume,
            "vol_threshold": vol_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, N, p, hold_max):
    ind = indicators(df, n, k, N, p, hold_max)
    close = df["close"]

    # Condición cruda de entrada: clímax de tics + retorno negativo + cierre bajo la banda.
    raw_entry = (
        (ind["volume"] > ind["vol_threshold"])
        & (ind["ret"] < 0)
        & (close < ind["lower_band"])
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sma_vals = ind["sma"].values
    raw_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    n_bars = len(df)

    for t in range(n_bars):
        if in_position:
            bars_held = t - entry_idx
            sma_t = sma_vals[t]
            mean_reversion = (not np.isnan(sma_t)) and (close_vals[t] > sma_t)
            timeout = bars_held >= hold_max
            if mean_reversion or timeout:
                exits.iloc[t] = True
                in_position = False
                entry_idx = -1
        else:
            if raw_vals[t]:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t

    return entries, exits