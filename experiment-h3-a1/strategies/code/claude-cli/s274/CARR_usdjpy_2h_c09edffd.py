import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (100, 300, "int"),
    "n_corta": (10, 40, "int"),
    "n_vol": (10, 40, "int"),
    "k_pullback": (1.0, 3.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_media, n_corta, n_vol, k_pullback, hold_max):
    close = df["close"]
    low = df["low"]

    media_larga = close.rolling(n_media, min_periods=n_media).mean()
    media_corta = close.rolling(n_corta, min_periods=n_corta).mean()
    vol_corta = close.rolling(n_vol, min_periods=n_vol).std()

    umbral_pullback = media_corta - k_pullback * vol_corta
    desviacion = (close - media_corta) / vol_corta

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["media_corta"] = media_corta
    out["vol_corta"] = vol_corta
    out["umbral_pullback"] = umbral_pullback
    out["desviacion_tipificada"] = desviacion
    out["rechazo"] = close > low
    return out


def generate_signals(df, n_media, n_corta, n_vol, k_pullback, hold_max):
    close = df["close"]
    low = df["low"]

    media_larga = close.rolling(n_media, min_periods=n_media).mean()
    media_corta = close.rolling(n_corta, min_periods=n_corta).mean()
    vol_corta = close.rolling(n_vol, min_periods=n_vol).std()

    umbral_pullback = media_corta - k_pullback * vol_corta

    regimen_carry_activo = close > media_larga
    pullback_profundo = close < umbral_pullback
    rechazo = close > low

    entries = (regimen_carry_activo & pullback_profundo & rechazo).fillna(False)

    salida_reversion = (close > media_corta).fillna(False)

    entries_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)
    salida_arr = salida_reversion.to_numpy()

    for i in entries_idx:
        limite = min(i + hold_max, n - 1)
        salida_en_ventana = np.flatnonzero(salida_arr[i + 1:limite + 1])
        if salida_en_ventana.size > 0:
            exits_arr[i + 1 + salida_en_ventana[0]] = True
        else:
            exits_arr[limite] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits