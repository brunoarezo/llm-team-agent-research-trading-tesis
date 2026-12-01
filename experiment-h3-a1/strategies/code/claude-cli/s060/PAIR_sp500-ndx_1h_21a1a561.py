import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_z, z_ent, z_sal, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    desv = log_ratio.rolling(window=n_z, min_periods=n_z).std()

    z_score = (log_ratio - media) / desv.replace(0, np.nan)

    in_session = (df_a.index.hour >= 14) & (df_a.index.hour <= 20)
    in_session = pd.Series(in_session, index=df_a.index)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "z_score": z_score,
            "in_session": in_session,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_ent, z_sal, hold_max):
    ind = indicators(df_a, df_b, n_z, z_ent, z_sal, hold_max)
    z = ind["z_score"]
    sesion = ind["in_session"]

    valido = z.notna() & sesion

    entradas_largo = valido & (z < -z_ent)
    entradas_corto = valido & (z > z_ent)

    # Exclusividad: si por algún motivo coinciden, se descartan ambas
    choque = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~choque
    entradas_corto = entradas_corto & ~choque

    cruce_salida = z.abs() <= z_sal

    n = len(z)
    idx = z.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    entradas_largo_out = pd.Series(False, index=idx)
    entradas_corto_out = pd.Series(False, index=idx)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    cruce_salida_vals = cruce_salida.values

    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)
    ent_largo_arr = np.zeros(n, dtype=bool)
    ent_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if (valido_vals[i] and cruce_salida_vals[i]) or barras_en_pos >= hold_max:
                sal_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (valido_vals[i] and cruce_salida_vals[i]) or barras_en_pos >= hold_max:
                sal_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_vals[i]:
                ent_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                ent_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo_out = pd.Series(ent_largo_arr, index=idx)
    entradas_corto_out = pd.Series(ent_corto_arr, index=idx)
    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo_out, salidas_largo, entradas_corto_out, salidas_corto