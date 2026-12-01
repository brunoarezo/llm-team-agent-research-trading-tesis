import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (50, 250, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, hold_max):
    # df_a = gbpusd, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # residuo log con beta fija = 1
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (r - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["residuo"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # spread barato -> primer cruce hacia abajo de -umbral -> entrada LARGO spread
    cond_barato = (z <= -umbral_entrada) & (z_prev > -umbral_entrada)
    # spread caro -> primer cruce hacia arriba de +umbral -> entrada CORTO spread
    cond_caro = (z >= umbral_entrada) & (z_prev < umbral_entrada)

    valid = z.notna() & z_prev.notna()
    cond_barato = cond_barato & valid
    cond_caro = cond_caro & valid

    z_vals = z.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for t in range(n):
        z_t = z_vals[t]

        if posicion == 0:
            if not math.isnan(z_t):
                if cond_barato_vals[t]:
                    posicion = 1
                    barras_en_posicion = 0
                    entradas_largo_vals[t] = True
                elif cond_caro_vals[t]:
                    posicion = -1
                    barras_en_posicion = 0
                    entradas_corto_vals[t] = True
        else:
            barras_en_posicion += 1
            salir = False

            if not math.isnan(z_t):
                if posicion == 1 and z_t >= 0.0:
                    salir = True
                elif posicion == -1 and z_t <= 0.0:
                    salir = True

            if not salir and barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_vals[t] = True
                else:
                    salidas_corto_vals[t] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto