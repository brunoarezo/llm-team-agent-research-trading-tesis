import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ancla": (10, 60, "int"),
    "n_vol": (5, 30, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (-1.0, 1.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _sesion_overlap(index):
    # Ventana de solapamiento Londres-Fráncfort-Nueva York en hora UTC: 12:00-16:00.
    horas = index.hour
    return (horas >= 12) & (horas < 16)


def indicators(df, n_ancla, n_vol, umbral_z, salida_z, hold_max):
    close = df["close"]
    log_close = np.log(close)

    media_ancla = log_close.rolling(n_ancla, min_periods=n_ancla).mean()
    d = log_close - media_ancla

    ret_log = log_close.diff()
    vol_reciente = ret_log.rolling(n_vol, min_periods=n_vol).std()

    z = d / (vol_reciente * math.sqrt(n_ancla))
    z = z.replace([np.inf, -np.inf], np.nan)

    vol_mediana = vol_reciente.rolling(500, min_periods=n_vol).median()

    out = pd.DataFrame(index=df.index)
    out["log_close"] = log_close
    out["media_ancla"] = media_ancla
    out["d"] = d
    out["vol_reciente"] = vol_reciente
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    return out


def generate_signals(df, n_ancla, n_vol, umbral_z, salida_z, hold_max):
    ind = indicators(df, n_ancla, n_vol, umbral_z, salida_z, hold_max)
    z = ind["z"]
    vol_reciente = ind["vol_reciente"]
    vol_mediana = ind["vol_mediana"]
    close = df["close"]

    mult_reg = 2.0
    stop_vol = 3.0

    en_sesion = _sesion_overlap(df.index)
    salto_volatilidad = vol_reciente > (mult_reg * vol_mediana)

    barata = z < -umbral_z
    valido = en_sesion & (~salto_volatilidad) & z.notna() & vol_mediana.notna()

    entradas_raw = barata & valido

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    precio_entrada = np.nan
    vol_entrada = np.nan

    z_vals = z.values
    close_vals = close.values
    vol_vals = vol_reciente.values
    entradas_raw_vals = entradas_raw.values

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                en_posicion = True
                barras_en_pos = 0
                precio_entrada = close_vals[i]
                vol_entrada = vol_vals[i]
                entradas_arr[i] = True
        else:
            barras_en_pos += 1
            z_i = z_vals[i]
            salir = False

            if not np.isnan(z_i) and z_i > salida_z:
                salir = True

            if barras_en_pos >= hold_max:
                salir = True

            if not np.isnan(vol_entrada) and not np.isnan(close_vals[i]):
                if close_vals[i] < precio_entrada - stop_vol * vol_entrada * precio_entrada:
                    salir = True

            if salir:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                precio_entrada = np.nan
                vol_entrada = np.nan

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas