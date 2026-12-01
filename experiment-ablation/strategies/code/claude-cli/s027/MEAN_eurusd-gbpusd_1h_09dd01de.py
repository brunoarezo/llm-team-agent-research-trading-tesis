import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 240, "int"),
    "z_entrada": (1.2, 2.6, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "barras_max": (12, 96, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion

    hora_londres = df_a.index.hour
    horario_liquido = (hora_londres >= 7) & (hora_londres <= 17)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["horario_liquido"] = horario_liquido

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, barras_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, barras_max)
    zscore = ind["zscore"]
    horario_liquido = ind["horario_liquido"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valores = zscore.to_numpy()
    liquido_valores = horario_liquido.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_valores[i]

        if np.isnan(z):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if liquido_valores[i]:
                if z < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif z > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1

            if posicion == 1:
                salir_por_reversion = z >= -z_salida
                salir_por_stop = z <= -z_stop
                salir_por_tiempo = barras_en_posicion >= barras_max
                if salir_por_reversion or salir_por_stop or salir_por_tiempo:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

            elif posicion == -1:
                salir_por_reversion = z <= z_salida
                salir_por_stop = z >= z_stop
                salir_por_tiempo = barras_en_posicion >= barras_max
                if salir_por_reversion or salir_por_stop or salir_por_tiempo:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto