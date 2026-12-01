import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_floor": (0.3, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, vol_floor, hold_max):
    # df_a = nzdusd, df_b = usdcad
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    # s = log(nzdusd) + log(usdcad) -> cancela el usd, equivale a log(nzdcad)
    s = np.log(close_a) + np.log(close_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / sigma

    # mediana histórica de la volatilidad del spread, calculada SOLO con
    # información pasada (shift(1) antes de la mediana expansiva)
    sigma_mediana = sigma.shift(1).expanding(min_periods=ventana).median()
    sigma_piso = vol_floor * sigma_mediana
    vol_ok = sigma >= sigma_piso

    out = pd.DataFrame(
        {
            "spread": s,
            "media_movil": media,
            "sigma": sigma,
            "z": z,
            "sigma_mediana": sigma_mediana,
            "sigma_piso": sigma_piso,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, vol_floor, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, vol_floor, hold_max)

    idx = df_a.index
    n = len(idx)

    z_vals = ind["z"].to_numpy(copy=True)
    vol_ok_vals = ind["vol_ok"].to_numpy(copy=True)

    # Listas nativas de Python: nunca se escribe sobre un array numpy
    # derivado de un DataFrame (evita el error "assignment destination
    # is read-only" que ocurría al mutar in-place una vista de pandas).
    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = bool(vol_ok_vals[i]) if not (vol_ok_vals[i] is None) else False

        if not np.isfinite(zi):
            continue

        salio_esta_barra = False

        if posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
                salio_esta_barra = True
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0
                salio_esta_barra = True

        # No se abre una posición nueva en la misma barra en que se cerró
        # la anterior: mantiene las cuatro señales mutuamente excluyentes.
        if posicion == 0 and not salio_esta_barra:
            if vi and zi < -entry_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > entry_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto