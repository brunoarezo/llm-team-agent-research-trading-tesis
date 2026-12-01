import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "act_min": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_exit, act_min, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    vol_a = df_a["volume"].reindex(idx)
    vol_b = df_b["volume"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    act_a = vol_a / vol_a.rolling(ventana, min_periods=ventana).mean()
    act_b = vol_b / vol_b.rolling(ventana, min_periods=ventana).mean()

    ret2_a = close_a / close_a.shift(2) - 1.0
    ret2_b = close_b / close_b.shift(2) - 1.0

    a_mas_activa = act_a > act_b
    max_act = act_a.where(a_mas_activa, act_b)

    a_se_movio_mas = ret2_a.abs() > ret2_b.abs()
    asimetria_ok = a_mas_activa == a_se_movio_mas

    actividad_ok = (max_act > act_min) & asimetria_ok

    barato = (z < -umbral_z) & actividad_ok
    caro = (z > umbral_z) & actividad_ok

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "act_a": act_a,
            "act_b": act_b,
            "ret2_a": ret2_a,
            "ret2_b": ret2_b,
            "max_act": max_act,
            "actividad_ok": actividad_ok,
            "barato": barato,
            "caro": caro,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, act_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, act_min, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    barato = ind["barato"].to_numpy(dtype=bool)
    caro = ind["caro"].to_numpy(dtype=bool)
    valido = np.isfinite(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for t in range(n):
        if not valido[t]:
            continue

        if posicion == 1:
            barras_en_posicion += 1
            if abs(z[t]) < z_exit or barras_en_posicion >= hold_max:
                salidas_largo[t] = True
                posicion = 0
                barras_en_posicion = 0
                continue

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(z[t]) < z_exit or barras_en_posicion >= hold_max:
                salidas_corto[t] = True
                posicion = 0
                barras_en_posicion = 0
                continue

        if posicion == 0:
            if barato[t]:
                entradas_largo[t] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro[t]:
                entradas_corto[t] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto