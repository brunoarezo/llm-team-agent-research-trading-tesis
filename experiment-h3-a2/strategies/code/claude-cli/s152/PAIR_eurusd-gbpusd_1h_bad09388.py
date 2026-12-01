import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "k_entrada": (1.0, 3.5, "float"),
    "k_salida": (0.0, 1.5, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df_a, df_b, vol_n, k_entrada, k_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    d = ret_a - ret_b
    sd = d.rolling(window=vol_n, min_periods=vol_n).std()

    z = d / sd

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["sd"] = sd
    out["z"] = z
    out["umbral_entrada"] = k_entrada
    out["umbral_salida"] = k_salida
    return out


def generate_signals(df_a, df_b, vol_n, k_entrada, k_salida, hold_max):
    ind = indicators(df_a, df_b, vol_n, k_entrada, k_salida, hold_max)
    d = ind["d"]
    sd = ind["sd"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = d.to_numpy()
    sd_vals = sd.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0
    d_acumulado = 0.0
    signo_inicial = 0

    for i in range(n):
        di = d_vals[i]
        sdi = sd_vals[i]

        valido = not (math.isnan(di) or math.isnan(sdi)) and sdi > 0

        if estado == 0:
            if valido:
                umbral = k_entrada * sdi
                if di < -umbral:
                    entradas_largo.iloc[i] = True
                    estado = 1
                    barras_en_pos = 0
                    d_acumulado = di
                    signo_inicial = -1
                elif di > umbral:
                    entradas_corto.iloc[i] = True
                    estado = -1
                    barras_en_pos = 0
                    d_acumulado = di
                    signo_inicial = 1
        else:
            # Acumular diferencial desde la entrada usando la barra actual (ya cerrada)
            di_para_acumular = di if not math.isnan(di) else 0.0
            d_acumulado += di_para_acumular
            barras_en_pos += 1

            umbral_salida = k_salida * sdi if valido else 0.0

            salir_por_reversion = False
            if signo_inicial == -1:
                # entramos porque d era muy negativo; salimos si el acumulado
                # vuelve a cero o se vuelve positivo (cambia de signo)
                if d_acumulado > -umbral_salida:
                    salir_por_reversion = True
            elif signo_inicial == 1:
                if d_acumulado < umbral_salida:
                    salir_por_reversion = True

            salir_por_tiempo = barras_en_pos >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if estado == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0
                d_acumulado = 0.0
                signo_inicial = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto