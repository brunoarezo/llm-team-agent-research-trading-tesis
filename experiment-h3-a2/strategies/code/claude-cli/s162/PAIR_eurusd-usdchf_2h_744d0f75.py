import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a + log_b

    media = r.rolling(window=z_n, min_periods=z_n).mean()
    desv = r.rolling(window=z_n, min_periods=z_n).std()

    z = (r - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & z_prev.notna()

    cruce_bajo_entrada = valid & (z < -z_entrada) & (z_prev >= -z_entrada)
    cruce_alto_entrada = valid & (z > z_entrada) & (z_prev <= z_entrada)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    cruce_bajo_vals = cruce_bajo_entrada.to_numpy()
    cruce_alto_vals = cruce_alto_entrada.to_numpy()
    valid_vals = valid.to_numpy()

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if cruce_bajo_vals[i]:
                position = 1
                barras_en_pos = 0
                ent_l[i] = True
            elif cruce_alto_vals[i]:
                position = -1
                barras_en_pos = 0
                ent_c[i] = True
        else:
            barras_en_pos += 1
            zi = z_vals[i]
            salir = False
            if valid_vals[i] and not np.isnan(zi) and abs(zi) < z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if position == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                position = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=df_a.index)
    salidas_largo = pd.Series(sal_l, index=df_a.index)
    entradas_corto = pd.Series(ent_c, index=df_a.index)
    salidas_corto = pd.Series(sal_c, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto