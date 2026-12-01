import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 12, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "n_vol": (10, 60, "int"),
    "n_tendencia": (20, 120, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_caida, k_sigma, n_vol, n_tendencia, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret1 = close.pct_change()

    ret_acum = close.pct_change(n_caida)

    vol_std = ret1.rolling(n_vol).std()

    sma_tendencia = close.rolling(n_tendencia).mean()

    vol_mediana = volume.rolling(n_vol).median()

    umbral_caida = -k_sigma * vol_std

    max_caida = close.rolling(n_caida).max()

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["vol_std"] = vol_std
    out["umbral_caida"] = umbral_caida
    out["sma_tendencia"] = sma_tendencia
    out["vol_mediana"] = vol_mediana
    out["max_caida"] = max_caida
    out["volume"] = volume
    out["close"] = close

    return out


def generate_signals(df, n_caida, k_sigma, n_vol, n_tendencia, hold_bars):
    ind = indicators(df, n_caida, k_sigma, n_vol, n_tendencia, hold_bars)

    close = df["close"]
    volume = df["volume"]

    caida_fuerte = ind["ret_acum"] < ind["umbral_caida"]
    tendencia_alcista = close > ind["sma_tendencia"]
    flujo_forzado = volume > ind["vol_mediana"]

    entries = caida_fuerte & tendencia_alcista & flujo_forzado
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    max_caida_actual = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    max_caida_arr = ind["max_caida"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salida_tiempo = barras_en_pos >= hold_bars
            salida_recuperacion = (
                not np.isnan(max_caida_actual) and close_arr[i] > max_caida_actual
            )
            if salida_tiempo or salida_recuperacion:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                max_caida_actual = np.nan
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0
            max_caida_actual = max_caida_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits