import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 120, "int"),
}


def _log_ratio_z(df_a, df_b, lookback_bars):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=lookback_bars, min_periods=lookback_bars).mean()
    desviacion = log_ratio.rolling(window=lookback_bars, min_periods=lookback_bars).std(ddof=0)
    z = (log_ratio - media) / desviacion.replace(0.0, np.nan)
    return log_ratio, media, desviacion, z


def indicators(df_a, df_b, lookback_bars, z_entrada, z_salida, hold_max):
    log_ratio, media, desviacion, z = _log_ratio_z(df_a, df_b, lookback_bars)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = z
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, lookback_bars, z_entrada, z_salida, hold_max):
    _, _, _, z = _log_ratio_z(df_a, df_b, lookback_bars)

    n = len(z)
    idx = z.index
    z_vals = z.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # 0 = plano, 1 = largo el spread, -1 = corto el spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin dato válido: no se puede evaluar entrada ni salida por z-score,
            # pero sí puede vencer el límite de barras si ya estábamos en posición
            if estado != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if estado == 1:
                        salidas_largo[i] = True
                    else:
                        salidas_corto[i] = True
                    estado = 0
                    barras_en_pos = 0
            continue

        if estado == 0:
            # solo evaluamos entradas cuando estamos planos
            if zi <= -z_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi >= z_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            # convergencia: el z-score sube de vuelta hacia z_salida (parcial)
            if zi >= -z_salida:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= z_salida:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto