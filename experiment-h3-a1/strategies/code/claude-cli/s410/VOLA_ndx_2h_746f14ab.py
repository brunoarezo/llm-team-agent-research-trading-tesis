import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_corta": (3, 20, "int"),
    "vent_larga": (20, 100, "int"),
    "ratio_vol": (0.5, 0.95, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, vent_corta, vent_larga, ratio_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    vol_corta = log_ret.rolling(vent_corta).std()
    vol_larga = log_ret.rolling(vent_larga).std()

    ratio = vol_corta / vol_larga

    ma_larga = close.rolling(vent_larga).mean()

    rng = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["ratio_vol_corta_larga"] = ratio
    out["ma_larga"] = ma_larga
    out["pos_en_rango"] = pos_en_rango
    out["close_sobre_ma"] = close > ma_larga

    return out


def generate_signals(df, vent_corta, vent_larga, ratio_vol, hold_bars):
    close = df["close"]
    ind = indicators(df, vent_corta, vent_larga, ratio_vol, hold_bars)

    ratio = ind["ratio_vol_corta_larga"]
    ma_larga = ind["ma_larga"]
    pos_en_rango = ind["pos_en_rango"]

    regimen_compresion = ratio < ratio_vol
    cierre_sobre_ma = close > ma_larga
    cierre_tercio_superior = pos_en_rango > 0.66

    condicion_entrada = regimen_compresion & cierre_sobre_ma & cierre_tercio_superior
    condicion_entrada = condicion_entrada.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    ratio_vals = ratio.values
    ma_vals = ma_larga.values
    close_vals = close.values
    cond_vals = condicion_entrada.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir_por_tiempo = barras_en_posicion >= hold_bars
            r = ratio_vals[i]
            salir_por_ruptura_vol = (not np.isnan(r)) and (r > 1.0)
            m = ma_vals[i]
            salir_por_stop_regimen = (not np.isnan(m)) and (close_vals[i] < m)

            if salir_por_tiempo or salir_por_ruptura_vol or salir_por_stop_regimen:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits