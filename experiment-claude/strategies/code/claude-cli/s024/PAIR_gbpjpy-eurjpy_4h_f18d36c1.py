import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_tendencia": (100, 300, "int"),
    "ventana_z": (60, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (2.5, 4.5, "float"),
    "max_barras": (10, 60, "int"),
}

# Constantes fijas del filtro de régimen (no son parámetros libres: solo
# acotan cuándo se permite operar, no aportan un grado de libertad adicional
# a optimizar más allá de los cinco declarados).
_VENTANA_REGIMEN_CORTA = 20
_MULT_REGIMEN = 3.0


def indicators(df_a, df_b, ventana_tendencia, ventana_z, umbral_entrada, umbral_salida, max_barras):
    idx = df_a.index
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ma_a = log_a.rolling(ventana_tendencia, min_periods=ventana_tendencia).mean()
    ma_b = log_b.rolling(ventana_tendencia, min_periods=ventana_tendencia).mean()

    detrend_a = log_a - ma_a
    detrend_b = log_b - ma_b

    spread = detrend_a - detrend_b

    spread_media = spread.rolling(ventana_z, min_periods=ventana_z).mean()
    spread_std = spread.rolling(ventana_z, min_periods=ventana_z).std()

    zscore = (spread - spread_media) / spread_std.replace(0.0, np.nan)

    std_corta = spread.rolling(_VENTANA_REGIMEN_CORTA, min_periods=_VENTANA_REGIMEN_CORTA).std()
    std_corta_mediana = std_corta.rolling(ventana_z, min_periods=ventana_z).median()
    ratio_regimen = std_corta / std_corta_mediana.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "ma_a": ma_a,
            "ma_b": ma_b,
            "detrend_a": detrend_a,
            "detrend_b": detrend_b,
            "spread": spread,
            "spread_media": spread_media,
            "spread_std": spread_std,
            "zscore": zscore,
            "std_corta": std_corta,
            "std_corta_mediana": std_corta_mediana,
            "ratio_regimen": ratio_regimen,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana_tendencia, ventana_z, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana_tendencia, ventana_z, umbral_entrada, umbral_salida, max_barras)
    idx = ind.index
    z = ind["zscore"]
    ratio_regimen = ind["ratio_regimen"]

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    ratio_vals = ratio_regimen.to_numpy()

    posicion = 0  # 0 = plana, 1 = larga de spread, -1 = corta de spread
    barra_entrada = -1

    for i in range(n):
        zi = z_vals[i]
        ri = ratio_vals[i]
        z_valido = not (math.isnan(zi) if zi is not None else True)
        regimen_ok = (not math.isnan(ri)) and (ri <= _MULT_REGIMEN)

        if posicion == 0:
            if z_valido and regimen_ok:
                if zi < -umbral_entrada:
                    entradas_largo[i] = True
                    posicion = 1
                    barra_entrada = i
                elif zi > umbral_entrada:
                    entradas_corto[i] = True
                    posicion = -1
                    barra_entrada = i
        else:
            barras_en_posicion = i - barra_entrada
            forzada = barras_en_posicion >= max_barras
            ruptura = z_valido and (abs(zi) > umbral_salida)

            if posicion == 1:
                reversion = z_valido and (zi >= 0.0)
                if reversion or ruptura or forzada:
                    salidas_largo[i] = True
                    posicion = 0
                    barra_entrada = -1
            else:
                reversion = z_valido and (zi <= 0.0)
                if reversion or ruptura or forzada:
                    salidas_corto[i] = True
                    posicion = 0
                    barra_entrada = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto