import pandas as pd
import numpy as np

# Reversión del spread usdchf-eurusd invertido
# s_t = log(eurusd) + log(usdchf) ~ log(eurchf): serie estacionaria anclada
# por la gestión de rango del SNB. Operamos el spread (largo A / corto B)
# cuando el z-score de s_t se aleja de su media móvil, exigiendo además que
# la dispersión reciente del residuo sea suficientemente amplia (percentil
# mínimo sobre su propia distribución de 250 barras) para cubrir costes.

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # lookback para media/desv del spread s_t
    "umbral_z": (1.0, 3.0, "float"),    # |z| requerido para abrir posición
    "z_exit": (0.1, 1.0, "float"),      # |z| por debajo del cual se cierra por reversión
    "hold_max": (10, 200, "int"),       # barras máximas en posición antes de forzar salida
    "percentil_min": (0.0, 0.6, "float"),  # percentil mínimo de dispersión (0-1) sobre 250 barras
}


def indicators(df_a, df_b, ventana, umbral_z, z_exit, hold_max, percentil_min):
    # df_a = eurusd, df_b = usdchf
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a + log_b  # ~ log(eurchf), serie objetivo de reversión

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (s - media) / desv

    # Filtro de amplitud: la desviación actual debe superar el percentil
    # `percentil_min` de su propia distribución reciente (causal, 250 barras).
    amp_threshold = desv.rolling(window=250, min_periods=ventana).quantile(percentil_min)
    amplitud_ok = desv > amp_threshold

    out = pd.DataFrame(
        {
            "s": s,
            "media": media,
            "desv": desv,
            "z": z,
            "amp_threshold": amp_threshold,
            "amplitud_ok": amplitud_ok.astype(bool),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, hold_max, percentil_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, hold_max, percentil_min)

    z = ind["z"].values
    amplitud_ok = ind["amplitud_ok"].values
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        zi_valid = not np.isnan(zi)

        if position == 0:
            if zi_valid and amplitud_ok[i]:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            reverted = zi_valid and abs(zi) < z_exit
            timed_out = bars_in_pos >= hold_max

            if position == 1 and (reverted or timed_out):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (reverted or timed_out):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto