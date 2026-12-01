import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: Reversión del spread AUDUSD-NZDUSD por z-score del residuo log
# en 4h, con filtro de dispersión mínima.
# ---------------------------------------------------------------------------
# "Largo" = largo el spread (comprar audusd, vender nzdusd).
# "Corto" = corto el spread (vender audusd, comprar nzdusd).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # lookback de la media/desv. del residuo
    "entry_z": (1.0, 3.5, "float"),     # umbral de entrada en z-score
    "exit_z": (0.1, 1.5, "float"),      # umbral de salida en z-score
    "max_hold": (5, 60, "int"),         # barras máximas en posición
    "disp_lookback": (100, 500, "int"),  # ventana para la mediana de dispersión
}


def _residuo_log(df_a, df_b):
    # Alinea ambos marcos por índice (sin mirar al futuro, solo intersección)
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)
    residuo = np.log(close_a) - np.log(close_b)
    return residuo, idx


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold, disp_lookback):
    residuo, idx = _residuo_log(df_a, df_b)

    # Media y desviación del residuo calculadas SOLO con datos cerrados hasta
    # la barra anterior (shift(1) antes del rolling => nunca usa la barra actual)
    media = residuo.shift(1).rolling(ventana, min_periods=ventana).mean()
    desv = residuo.shift(1).rolling(ventana, min_periods=ventana).std()

    zscore = (residuo - media) / desv.replace(0.0, np.nan)

    # Filtro de dispersión mínima: la desviación actual (ya causal, ver arriba)
    # debe superar su propia mediana móvil de las últimas disp_lookback barras.
    mediana_desv = desv.rolling(disp_lookback, min_periods=disp_lookback).median()
    dispersion_ok = (desv > mediana_desv).astype(float)

    out = pd.DataFrame(index=idx)
    out["residuo"] = residuo
    out["media_residuo"] = media
    out["desv_residuo"] = desv
    out["zscore"] = zscore
    out["mediana_desv"] = mediana_desv
    out["dispersion_ok"] = dispersion_ok
    out["umbral_entry_sup"] = entry_z
    out["umbral_entry_inf"] = -entry_z
    out["umbral_exit_sup"] = exit_z
    out["umbral_exit_inf"] = -exit_z
    out["max_hold"] = max_hold

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_hold, disp_lookback):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold, disp_lookback)
    idx = ind.index

    z = ind["zscore"].to_numpy()
    disp_ok = ind["dispersion_ok"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        di = disp_ok[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        if estado != 0:
            barras_en_pos += 1
            cierre_por_reversion = abs(zi) < exit_z
            cierre_por_tiempo = barras_en_pos >= max_hold
            if cierre_por_reversion or cierre_por_tiempo:
                if estado == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0
            continue  # no reabrir posición en la misma barra del cierre

        if di > 0.5:
            if zi < -entry_z:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > entry_z:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto