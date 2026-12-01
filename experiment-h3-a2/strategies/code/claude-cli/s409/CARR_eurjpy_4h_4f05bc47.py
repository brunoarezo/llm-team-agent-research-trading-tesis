import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (80, 320, "int"),
    "sma_corto": (8, 32, "int"),
    "retro_barras": (5, 24, "int"),
    "vol_ratio": (0.7, 1.5, "float"),
    "hold_max": (5, 32, "int"),
}


def indicators(df, sma_largo, sma_corto, retro_barras, vol_ratio, hold_max):
    close = df["close"]

    sma_l = close.rolling(sma_largo, min_periods=sma_largo).mean()
    sma_c = close.rolling(sma_corto, min_periods=sma_corto).mean()

    roll_min = close.rolling(retro_barras, min_periods=retro_barras).min()
    roll_max = close.rolling(retro_barras, min_periods=retro_barras).max()
    rango = roll_max - roll_min
    pos_rango = (close - roll_min) / rango.replace(0, np.nan)

    log_ret = np.log(close / close.shift(1))
    vol_corta_ventana = max(int(sma_corto), 2)
    vol_larga_ventana = max(vol_corta_ventana * 5, vol_corta_ventana + 1)

    vol_corta = log_ret.rolling(vol_corta_ventana, min_periods=vol_corta_ventana).std()
    vol_larga = log_ret.rolling(vol_larga_ventana, min_periods=vol_larga_ventana).std()
    vol_ratio_actual = vol_corta / vol_larga.replace(0, np.nan)

    max_previo_retro = roll_max.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_l
    out["sma_corto"] = sma_c
    out["pos_rango"] = pos_rango
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["vol_ratio_actual"] = vol_ratio_actual
    out["max_previo_retro"] = max_previo_retro
    return out


def generate_signals(df, sma_largo, sma_corto, retro_barras, vol_ratio, hold_max):
    close = df["close"]
    ind = indicators(df, sma_largo, sma_corto, retro_barras, vol_ratio, hold_max)

    tendencia_alcista = close > ind["sma_largo"]
    retroceso = (close < ind["sma_corto"]) | (ind["pos_rango"] < 0.35)
    calma = ind["vol_ratio_actual"] <= vol_ratio

    valid = ind["sma_largo"].notna() & ind["sma_corto"].notna() & ind["pos_rango"].notna() & ind["vol_ratio_actual"].notna()

    entradas_raw = tendencia_alcista & retroceso & calma & valid
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    max_previo_entrada = np.nan

    sma_corto_vals = ind["sma_corto"].values
    sma_largo_vals = ind["sma_largo"].values
    vol_ratio_actual_vals = ind["vol_ratio_actual"].values
    max_previo_retro_vals = ind["max_previo_retro"].values
    close_vals = close.values
    entradas_raw_vals = entradas_raw.values

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                max_previo_entrada = max_previo_retro_vals[i]
        else:
            barras_en_posicion += 1
            salir = False

            if not np.isnan(sma_corto_vals[i]) and not np.isnan(max_previo_entrada):
                if close_vals[i] > sma_corto_vals[i] and close_vals[i] > max_previo_entrada:
                    salir = True

            if barras_en_posicion >= hold_max:
                salir = True

            if not np.isnan(vol_ratio_actual_vals[i]) and vol_ratio_actual_vals[i] > 2 * vol_ratio:
                salir = True

            if not np.isnan(sma_largo_vals[i]) and close_vals[i] < sma_largo_vals[i]:
                salir = True

            if salir:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                max_previo_entrada = np.nan

    return entradas, salidas