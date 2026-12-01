import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 80, "int"),
    "k_entrada": (1.0, 3.5, "float"),
    "n_vol": (10, 80, "int"),
    "vol_max": (0.5, 1.2, "float"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, n_ma, k_entrada, n_vol, vol_max, max_hold):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    sd = close.rolling(window=n_ma, min_periods=n_ma).std()
    banda_inferior = ma - k_entrada * sd

    vol_ma = volume.rolling(window=n_vol, min_periods=n_vol).mean()
    vol_umbral = vol_ma * vol_max

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["banda_inferior"] = banda_inferior
    out["vol_ma"] = vol_ma
    out["vol_umbral"] = vol_umbral
    out["dist_banda"] = close - banda_inferior
    out["dist_media"] = close - ma
    return out


def generate_signals(df, n_ma, k_entrada, n_vol, vol_max, max_hold):
    close = df["close"]
    ind = indicators(df, n_ma, k_entrada, n_vol, vol_max, max_hold)

    ma = ind["ma"]
    banda_inferior = ind["banda_inferior"]
    vol_umbral = ind["vol_umbral"]
    volume = df["volume"]

    cond_precio = close < banda_inferior
    cond_volumen = volume < vol_umbral
    datos_validos = ma.notna() & vol_umbral.notna()

    entries_raw = cond_precio & cond_volumen & datos_validos

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    ma_vals = ma.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            barras_transcurridas = i - entry_idx
            cierre_por_media = (
                not np.isnan(ma_vals[i]) and close_vals[i] > ma_vals[i]
            )
            vencimiento = barras_transcurridas >= max_hold

            if cierre_por_media or vencimiento:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits