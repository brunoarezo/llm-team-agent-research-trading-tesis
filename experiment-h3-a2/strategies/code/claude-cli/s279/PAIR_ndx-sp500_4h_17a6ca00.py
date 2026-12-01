import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 400, "int"),
    "k": (1.0, 4.0, "float"),
    "exit_frac": (0.1, 0.9, "float"),
    "hold_max": (10, 400, "int"),
}


def indicators(df_a, df_b, ma_n, k, exit_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    ancla = ratio.rolling(window=ma_n, min_periods=ma_n).mean()
    d = ratio / ancla - 1.0
    sd = d.rolling(window=ma_n, min_periods=ma_n).std()

    banda_sup = k * sd
    banda_inf = -k * sd
    banda_exit = exit_frac * k * sd

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["ancla"] = ancla
    out["d"] = d
    out["sd"] = sd
    out["banda_sup"] = banda_sup
    out["banda_inf"] = banda_inf
    out["banda_exit"] = banda_exit
    return out


def generate_signals(df_a, df_b, ma_n, k, exit_frac, hold_max):
    ind = indicators(df_a, df_b, ma_n, k, exit_frac, hold_max)
    d = ind["d"]
    sd = ind["sd"]

    valid = d.notna() & sd.notna() & (sd > 0)

    umbral_entrada_sup = k * sd
    umbral_entrada_inf = -k * sd
    umbral_salida = exit_frac * k * sd

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    d_vals = d.values
    valid_vals = valid.values
    umb_sup_vals = umbral_entrada_sup.values
    umb_inf_vals = umbral_entrada_inf.values
    umb_sal_vals = umbral_salida.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        di = d_vals[i]

        if posicion == 0:
            if di < umb_inf_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif di > umb_sup_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(di) < umb_sal_vals[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(di) < umb_sal_vals[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto