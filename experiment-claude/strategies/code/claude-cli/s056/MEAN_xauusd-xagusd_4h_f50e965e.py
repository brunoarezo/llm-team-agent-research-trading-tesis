import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.0, 1.5, "float"),
    "umbral_pendiente": (0.0005, 0.02, "float"),
    "max_barras": (10, 100, "int"),
}


def _calcular(df_a, df_b, ventana, umbral_pendiente):
    """Cálculos comunes causales: ratio log, media móvil, desviación,
    z-score y pendiente de la media móvil (usando solo datos pasados)."""
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = np.log(close_a) - np.log(close_b)
    media_movil = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv_std = ratio.rolling(window=ventana, min_periods=ventana).std()

    with np.errstate(divide="ignore", invalid="ignore"):
        z_score = (ratio - media_movil) / desv_std
    z_score = z_score.replace([np.inf, -np.inf], np.nan)

    medio_ventana = max(int(ventana // 2), 1)
    # pendiente medida sobre las últimas N/2 barras, usando solo el pasado
    pendiente = (media_movil - media_movil.shift(medio_ventana)) / medio_ventana

    return idx, ratio, media_movil, desv_std, z_score, pendiente


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, umbral_pendiente, max_barras):
    idx, ratio, media_movil, desv_std, z_score, pendiente = _calcular(
        df_a, df_b, ventana, umbral_pendiente
    )
    return pd.DataFrame(
        {
            "ratio": ratio,
            "media_movil": media_movil,
            "desv_std": desv_std,
            "z_score": z_score,
            "pendiente": pendiente,
        },
        index=idx,
    )


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, umbral_pendiente, max_barras):
    idx, ratio, media_movil, desv_std, z_score, pendiente = _calcular(
        df_a, df_b, ventana, umbral_pendiente
    )

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z_score.to_numpy()
    pend_vals = pendiente.to_numpy()

    estado = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        pi = pend_vals[i]

        if np.isnan(zi) or np.isnan(pi):
            continue

        if estado == 0:
            deriva_ok = abs(pi) < umbral_pendiente
            if deriva_ok and zi < -umbral_z:
                entradas_largo[i] = True
                estado = 1
                barras_en_posicion = 0
            elif deriva_ok and zi > umbral_z:
                entradas_corto[i] = True
                estado = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if estado == 1:
                reversion = (zi >= 0.0) or (abs(zi) < umbral_salida_z)
                corte_tiempo = barras_en_posicion >= max_barras
                if reversion or corte_tiempo:
                    salidas_largo[i] = True
                    estado = 0
                    barras_en_posicion = 0
            elif estado == -1:
                reversion = (zi <= 0.0) or (abs(zi) < umbral_salida_z)
                corte_tiempo = barras_en_posicion >= max_barras
                if reversion or corte_tiempo:
                    salidas_corto[i] = True
                    estado = 0
                    barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto