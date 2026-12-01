import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "max_streak": (5, 60, "int"),
    "hold_max": (5, 120, "int"),
}


def _spread_z(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ret_a = log_a.diff()
    ret_b = log_b.diff()

    def _cumsum_window(ret):
        # suma acumulada de retornos DENTRO de cada ventana de `lookback`
        # barras cerradas (equivale a log-retorno acumulado desde el
        # inicio de la ventana), sin usar información futura.
        return ret.rolling(lookback).apply(lambda x: np.nansum(x), raw=True)

    cum_a = _cumsum_window(ret_a)
    cum_b = _cumsum_window(ret_b)

    spread = cum_a - cum_b
    media = spread.rolling(lookback).mean()
    desv = spread.rolling(lookback).std(ddof=0)
    z = (spread - media) / desv.replace(0, np.nan)
    return spread, media, desv, z


def indicators(df_a, df_b, lookback, z_in, max_streak, hold_max):
    spread, media, desv, z = _spread_z(df_a, df_b, lookback)

    umbral_bajo = -z_in * 0.5
    bajo_umbral = z <= umbral_bajo

    # racha de barras consecutivas con z por debajo del umbral suave,
    # calculada solo con datos pasados/actuales (sin mirar al futuro)
    grupo = (~bajo_umbral).cumsum()
    racha = bajo_umbral.groupby(grupo).cumsum()
    racha = racha.where(bajo_umbral, 0)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["racha_baja"] = racha
    return out


def generate_signals(df_a, df_b, lookback, z_in, max_streak, hold_max):
    ind = indicators(df_a, df_b, lookback, z_in, max_streak, hold_max)
    z = ind["z"]
    racha = ind["racha_baja"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_posicion = False
    lado = None  # "largo" o "corto"
    barras_en_pos = 0

    z_vals = z.to_numpy()
    racha_vals = racha.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        ri = racha_vals[i]

        if np.isnan(zi):
            if en_posicion:
                barras_en_pos += 1
            continue

        if en_posicion:
            barras_en_pos += 1
            if lado == "largo":
                if zi >= 0 or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    en_posicion = False
                    lado = None
                    barras_en_pos = 0
            else:
                if zi <= 0 or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    en_posicion = False
                    lado = None
                    barras_en_pos = 0
        else:
            # entrada en largo del spread: spread barato (z muy negativo)
            # pero sin racha sostenida por debajo del umbral suave
            if zi <= -z_in and ri <= max_streak:
                entradas_largo.iloc[i] = True
                en_posicion = True
                lado = "largo"
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto