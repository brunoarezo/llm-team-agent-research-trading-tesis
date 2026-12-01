import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_mom": (10, 100, "int"),
    "ventana_tics": (30, 200, "int"),
    "ventana_sma": (8, 60, "int"),
    "barras_max": (20, 120, "int"),
}


def indicators(df_a, df_b, ventana_mom, ventana_tics, ventana_sma, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    momentum = log_spread - log_spread.shift(ventana_mom)

    tick_activity = df_a["volume"]
    tick_mediana = tick_activity.rolling(window=ventana_tics, min_periods=ventana_tics).median()
    filtro_actividad = tick_activity > tick_mediana

    sma_spread = log_spread.rolling(window=ventana_sma, min_periods=ventana_sma).mean()

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["momentum"] = momentum
    out["tick_activity"] = tick_activity
    out["tick_mediana"] = tick_mediana
    out["filtro_actividad"] = filtro_actividad
    out["sma_spread"] = sma_spread
    return out


def generate_signals(df_a, df_b, ventana_mom, ventana_tics, ventana_sma, barras_max):
    ind = indicators(df_a, df_b, ventana_mom, ventana_tics, ventana_sma, barras_max)
    idx = df_a.index
    n = len(idx)

    log_spread = ind["log_spread"].to_numpy()
    momentum = ind["momentum"].to_numpy()
    sma_spread = ind["sma_spread"].to_numpy()
    filtro = ind["filtro_actividad"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        if i == 0:
            continue

        mom_ok = not math.isnan(momentum[i])
        filtro_ok = bool(filtro[i])

        if posicion == 0:
            if mom_ok and filtro_ok:
                if momentum[i] > 0:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif momentum[i] < 0:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida = False

            sma_ok = (
                not math.isnan(sma_spread[i])
                and not math.isnan(sma_spread[i - 1])
                and not math.isnan(log_spread[i - 1])
            )
            if sma_ok:
                cruce_abajo = log_spread[i - 1] >= sma_spread[i - 1] and log_spread[i] < sma_spread[i]
                cruce_arriba = log_spread[i - 1] <= sma_spread[i - 1] and log_spread[i] > sma_spread[i]
                if posicion == 1 and cruce_abajo:
                    salida = True
                elif posicion == -1 and cruce_arriba:
                    salida = True

            if barras_en_posicion >= barras_max:
                salida = True

            if salida:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto