import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta": (1.0, 4.0, "float"),
    "ventana_std": (60, 250, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "ventana_actividad": (60, 250, "int"),
    "horizonte": (3, 12, "int"),
}


def _residuo(df_a, df_b, beta):
    r_a = np.log(df_a["close"]).diff()
    r_b = np.log(df_b["close"]).diff()
    res = r_a - beta * r_b
    return res


def indicators(df_a, df_b, beta, ventana_std, k_entrada, ventana_actividad, horizonte):
    res = _residuo(df_a, df_b, beta)
    s = res.rolling(ventana_std, min_periods=ventana_std).std()

    vol_a = df_a["volume"]
    mediana_vol = vol_a.rolling(ventana_actividad, min_periods=ventana_actividad).median()
    actividad_alta = vol_a > mediana_vol

    umbral_sup = k_entrada * s
    umbral_inf = -k_entrada * s

    out = pd.DataFrame(index=df_a.index)
    out["res"] = res
    out["s"] = s
    out["umbral_sup"] = umbral_sup
    out["umbral_inf"] = umbral_inf
    out["vol_a"] = vol_a
    out["mediana_vol"] = mediana_vol
    out["actividad_alta"] = actividad_alta
    return out


def generate_signals(df_a, df_b, beta, ventana_std, k_entrada, ventana_actividad, horizonte):
    ind = indicators(df_a, df_b, beta, ventana_std, k_entrada, ventana_actividad, horizonte)
    res = ind["res"]
    s = ind["s"]
    actividad_alta = ind["actividad_alta"]

    valido = res.notna() & s.notna() & actividad_alta.notna()

    cond_barato = (res < -k_entrada * s) & actividad_alta & valido
    cond_caro = (res > k_entrada * s) & actividad_alta & valido

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    res_vals = res.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    res_entrada = 0.0
    res_acumulado = 0.0
    barras_en_pos = 0

    for i in range(n):
        r_i = res_vals[i]
        r_i_valido = not (r_i != r_i)  # not NaN

        if posicion == 0:
            if cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                res_entrada = r_i
                res_acumulado = 0.0
                barras_en_pos = 0
            elif cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                res_entrada = r_i
                res_acumulado = 0.0
                barras_en_pos = 0
        else:
            if r_i_valido:
                res_acumulado += r_i
                barras_en_pos += 1

            objetivo_reversion = 0.6 * abs(res_entrada)
            stop_adverso = 2.0 * abs(res_entrada)

            salir = False
            if posicion == 1:
                # el residuo acumulado debe subir (revertir) desde la entrada negativa
                if res_acumulado >= objetivo_reversion:
                    salir = True
                elif -res_acumulado >= stop_adverso:
                    salir = True
            else:
                if -res_acumulado >= objetivo_reversion:
                    salir = True
                elif res_acumulado >= stop_adverso:
                    salir = True

            if barras_en_pos >= horizonte:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                res_entrada = 0.0
                res_acumulado = 0.0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto