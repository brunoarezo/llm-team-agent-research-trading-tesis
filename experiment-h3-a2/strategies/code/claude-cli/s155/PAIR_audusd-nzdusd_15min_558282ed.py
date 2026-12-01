import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "k": (1.0, 4.0, "float"),
    "rev": (0.2, 0.9, "float"),
    "hold_max": (3, 30, "int"),
    "act_mult": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, vol_n, k, rev, hold_max, act_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    ret_a = np.log(close_a) - np.log(close_a.shift(1))
    ret_b = np.log(close_b) - np.log(close_b.shift(1))
    d = ret_a - ret_b

    s = d.rolling(vol_n).std().shift(1)

    vol_a_med = vol_a.rolling(vol_n).median().shift(1)
    vol_b_med = vol_b.rolling(vol_n).median().shift(1)
    activo = (vol_a > act_mult * vol_a_med) & (vol_b > act_mult * vol_b_med)

    barato = (s > 0) & (d <= -k * s) & activo
    caro = (s > 0) & (d >= k * s) & activo

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["s"] = s
    out["vol_a_med"] = vol_a_med
    out["vol_b_med"] = vol_b_med
    out["activo"] = activo
    out["barato"] = barato
    out["caro"] = caro

    return out


def generate_signals(df_a, df_b, vol_n, k, rev, hold_max, act_mult):
    ind = indicators(df_a, df_b, vol_n, k, rev, hold_max, act_mult)
    d = ind["d"]
    barato = ind["barato"].fillna(False)
    caro = ind["caro"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    d_vals = d.values
    barato_vals = barato.values
    caro_vals = caro.values

    # 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    d_entrada = 0.0
    acumulado = 0.0
    barras_en_pos = 0

    for i in range(n):
        di = d_vals[i]
        if np.isnan(di):
            di = 0.0

        if estado == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                estado = 1
                d_entrada = di
                acumulado = 0.0
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                estado = -1
                d_entrada = di
                acumulado = 0.0
                barras_en_pos = 0
        else:
            # ya estamos dentro: acumulamos el diferencial desde la entrada
            acumulado += di
            barras_en_pos += 1

            objetivo = rev * abs(d_entrada)

            if estado == 1:
                # entramos porque d_entrada era muy negativo; buscamos
                # reversion positiva del acumulado
                revertido = acumulado >= objetivo
                if revertido or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    estado = 0
                    d_entrada = 0.0
                    acumulado = 0.0
                    barras_en_pos = 0
            elif estado == -1:
                # entramos porque d_entrada era muy positivo; buscamos
                # reversion negativa del acumulado
                revertido = acumulado <= -objetivo
                if revertido or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    estado = 0
                    d_entrada = 0.0
                    acumulado = 0.0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto