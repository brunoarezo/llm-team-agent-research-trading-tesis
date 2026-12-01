import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ancla": (200, 800, "int"),
    "z_entrada": (1.5, 4.0, "float"),
    "z_salida": (0.2, 1.5, "float"),
    "mult_comp": (0.4, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_ancla, z_entrada, z_salida, mult_comp, hold_max):
    diff = df_a["close"] - df_b["close"]

    media = diff.rolling(window=n_ancla, min_periods=n_ancla).mean()
    desv = diff.rolling(window=n_ancla, min_periods=n_ancla).std()
    desv_corta = diff.rolling(window=30, min_periods=30).std()

    z = (diff - media) / desv

    comprimido = (desv_corta < (mult_comp * desv)).fillna(False)

    out = pd.DataFrame(
        {
            "diff": diff,
            "media_ancla": media,
            "desv_ancla": desv,
            "desv_corta": desv_corta,
            "z": z,
            "comprimido": comprimido,
        },
        index=diff.index,
    )
    return out


def generate_signals(df_a, df_b, n_ancla, z_entrada, z_salida, mult_comp, hold_max):
    ind = indicators(df_a, df_b, n_ancla, z_entrada, z_salida, mult_comp, hold_max)

    z_vals = ind["z"].to_numpy(dtype=float, copy=True)
    comp_vals = ind["comprimido"].to_numpy(dtype=bool, copy=True)
    n = len(z_vals)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ci = comp_vals[i]
        zi_valido = not np.isnan(zi)

        if estado == 0:
            if zi_valido and ci and zi < -z_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi_valido and ci and zi > z_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            if (zi_valido and abs(zi) < z_salida) or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if (zi_valido and abs(zi) < z_salida) or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx, dtype=bool),
        pd.Series(salidas_largo, index=idx, dtype=bool),
        pd.Series(entradas_corto, index=idx, dtype=bool),
        pd.Series(salidas_corto, index=idx, dtype=bool),
    )