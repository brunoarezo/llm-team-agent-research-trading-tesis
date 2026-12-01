import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (60, 200, "int"),
    "z_in": (1.2, 3.0, "float"),
    "ratio_rango": (0.6, 1.6, "float"),
    "hold_max": (12, 60, "int"),
    "z_stop": (2.5, 6.0, "float"),
}


def indicators(df, n, z_in, ratio_rango, hold_max, z_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=n, min_periods=n).mean()
    sd = close.rolling(window=n, min_periods=n).std(ddof=0)
    sd_safe = sd.replace(0.0, np.nan)
    z = (close - ma) / sd_safe

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr24 = tr.rolling(window=24, min_periods=24).mean()
    atr_median480 = atr24.rolling(window=480, min_periods=480).median()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    out["atr24"] = atr24
    out["atr_median480"] = atr_median480
    return out


def generate_signals(df, n, z_in, ratio_rango, hold_max, z_stop):
    ind = indicators(df, n, z_in, ratio_rango, hold_max, z_stop)
    z = ind["z"]
    atr24 = ind["atr24"]
    atr_median480 = ind["atr_median480"]

    close = df["close"]
    low_prev = df["low"].shift(1)

    # Condiciones crudas, evaluadas solo con datos de barras cerradas.
    raw_entry = (
        (z < -z_in)
        & (atr24 < ratio_rango * atr_median480)
        & (close > low_prev)
    ).fillna(False)

    z_reversion = (z >= -0.2).fillna(False)
    z_tendencia = (z < -z_stop).fillna(False)

    # Series nuevas y propias (no vistas de df ni de arrays de solo lectura)
    # para que la asignación por posición sea siempre válida.
    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(len(df)):
        if in_position:
            bars_in_pos += 1
            if bool(z_reversion.iloc[i]) or bool(z_tendencia.iloc[i]) or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits