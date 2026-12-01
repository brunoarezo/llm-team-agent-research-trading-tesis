import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_dev": (0.001, 0.02, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, min_dev, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion.replace(0.0, np.nan)
    abs_dev = (spread - media).abs()

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["abs_dev"] = abs_dev
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, min_dev, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, min_dev, hold_max)
    z = ind["z"]
    abs_dev = ind["abs_dev"]

    valid = z.notna()

    dev_ok = abs_dev >= min_dev

    cond_barato = valid & dev_ok & (z < -entry_z)
    cond_caro = valid & dev_ok & (z > entry_z)
    cond_cerca = valid & (z.abs() < exit_z)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    idx = z.index
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    cond_barato_arr = cond_barato.to_numpy()
    cond_caro_arr = cond_caro.to_numpy()
    cond_cerca_arr = cond_cerca.to_numpy()

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if cond_barato_arr[i]:
                posicion = 1
                barras_en_pos = 1
                ent_l[i] = True
            elif cond_caro_arr[i]:
                posicion = -1
                barras_en_pos = 1
                ent_c[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if cond_cerca_arr[i] or barras_en_pos > hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_cerca_arr[i] or barras_en_pos > hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto