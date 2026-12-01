import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_min": (0.0001, 0.01, "float"),
}


def _log_ratio(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    return np.log(close_a) - np.log(close_b)


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_min):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z_score = (log_ratio - media) / desviacion.replace(0.0, np.nan)

    # desviación relativa al nivel medio absoluto de la ventana, para filtrar
    # regímenes de spread plano (evita anclarse a una media no estacionaria
    # cuando la dispersión es demasiado pequeña para ser operable)
    vol_relativa = desviacion / media.abs().replace(0.0, np.nan)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z_score"] = z_score
    out["vol_relativa"] = vol_relativa
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, vol_min):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_min)
    z = ind["z_score"]
    vol_relativa = ind["vol_relativa"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_relativa.to_numpy()

    filtro_vol_ok = np.isfinite(vol_vals) & (vol_vals > vol_min)
    z_ok = np.isfinite(z_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        if not z_ok[i]:
            # sin datos suficientes todavía: si ya había posición abierta,
            # se mantiene pero no se generan nuevas señales
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if filtro_vol_ok[i]:
                if zi <= -z_in:
                    entradas_largo_np[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi >= z_in:
                    entradas_corto_np[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) <= z_out
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo_np[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto_np[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto