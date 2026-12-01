import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
    "comp_n": (10, 100, "int"),
}


def _ratio(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    idx = log_a.index.intersection(log_b.index)
    return (log_a.loc[idx] - log_b.loc[idx]).sort_index()


def indicators(df_a, df_b, z_n, z_ent, z_sal, hold_max, comp_n):
    spread = _ratio(df_a, df_b)

    media = spread.rolling(window=z_n, min_periods=z_n).mean().shift(1)
    desv = spread.rolling(window=z_n, min_periods=z_n).std().shift(1)

    z = (spread - media) / desv

    desv_mediana = desv.rolling(window=comp_n, min_periods=comp_n).median()
    filtro_compresion = desv >= desv_mediana

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["filtro_compresion"] = filtro_compresion

    return out


def generate_signals(df_a, df_b, z_n, z_ent, z_sal, hold_max, comp_n):
    ind = indicators(df_a, df_b, z_n, z_ent, z_sal, hold_max, comp_n)
    z = ind["z"]
    filtro = ind["filtro_compresion"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if bool(fi) and zi <= -z_ent:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif bool(fi) and zi >= z_ent:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_sal or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_sal or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto