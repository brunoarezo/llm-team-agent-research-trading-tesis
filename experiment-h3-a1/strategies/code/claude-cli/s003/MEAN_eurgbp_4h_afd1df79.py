import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (10, 40, "int"),       # ventana de la media móvil de referencia (base ~20)
    "k": (1.0, 3.0, "float"),           # múltiplo de desviación típica para el umbral de entrada (base ~1.8)
    "vol_median_period": (50, 200, "int"),  # ventana de la mediana de la desviación típica (base ~100)
    "max_hold": (10, 60, "int"),        # barras máximas en posición antes de la salida temporal (base ~30)
}


def indicators(df, ma_period, k, vol_median_period, max_hold):
    close = df["close"]

    sma = close.rolling(ma_period).mean()
    std = close.rolling(ma_period).std()
    std_median = std.rolling(vol_median_period).median()
    lower_threshold = sma - k * std

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["std_median"] = std_median
    out["lower_threshold"] = lower_threshold
    out["vol_filter_ok"] = std > std_median
    out["raw_long_condition"] = close < lower_threshold
    return out


def generate_signals(df, ma_period, k, vol_median_period, max_hold):
    close = df["close"]
    ind = indicators(df, ma_period, k, vol_median_period, max_hold)

    sma = ind["sma"]
    raw_entry = ind["raw_long_condition"] & ind["vol_filter_ok"]
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if raw_entry.iat[i]:
                entries.iat[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            close_i = close.iat[i]
            sma_i = sma.iat[i]
            mean_reverted = (not np.isnan(sma_i)) and (close_i > sma_i)
            time_stop = bars_held >= max_hold
            if mean_reverted or time_stop:
                exits.iat[i] = True
                in_position = False

    return entries, exits