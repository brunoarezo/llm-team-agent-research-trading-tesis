import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "max_barras": (12, 72, "int"),
    "stop_extra": (1.0, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, max_barras, stop_extra):
    # df_a = xauusd, df_b = xagusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    log_ratio = log_a - log_b

    # Media y desviacion del log-ratio calculadas exclusivamente con barras
    # anteriores a la actual: se calcula el rolling hasta la barra t y se
    # desplaza una posicion, de modo que en la fila t solo contiene
    # informacion de [t-ventana, t-1].
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std().shift(1)
    z = (log_ratio - media) / desviacion

    # Filtro de mecanismo: la magnitud del movimiento de cada pata en las
    # ultimas 3 barras cerradas, normalizada por la volatilidad propia de
    # cada pata (tambien estimada solo con barras anteriores).
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    std_ret_a = ret_a.rolling(window=ventana, min_periods=ventana).std().shift(1)
    std_ret_b = ret_b.rolling(window=ventana, min_periods=ventana).std().shift(1)

    mov_a_3 = log_a - log_a.shift(3)
    mov_b_3 = log_b - log_b.shift(3)

    mov_a_z = mov_a_3 / std_ret_a
    mov_b_z = mov_b_3 / std_ret_b

    filtro_mecanismo = (mov_b_z.abs() > mov_a_z.abs()).astype(int)

    # Ventana horaria de baja liquidez: cierre americano -> apertura Londres
    # (22:00-07:00 UTC), asumiendo indice de fecha en UTC.
    hora = pd.Series(df_a.index.hour, index=df_a.index)
    baja_liquidez = ((hora >= 22) | (hora < 7)).astype(int)

    # Nivel de stop por ampliacion del z-score (umbral de entrada + margen).
    z0_stop = pd.Series(umbral_z + stop_extra, index=df_a.index)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "mov_a_z": mov_a_z,
            "mov_b_z": mov_b_z,
            "filtro_mecanismo": filtro_mecanismo,
            "baja_liquidez": baja_liquidez,
            "z0_stop": z0_stop,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, max_barras, stop_extra):
    ind = indicators(df_a, df_b, ventana, umbral_z, max_barras, stop_extra)

    z = ind["z"].to_numpy()
    baja_liquidez = ind["baja_liquidez"].to_numpy().astype(bool)
    filtro_mecanismo = ind["filtro_mecanismo"].to_numpy().astype(bool)
    stop_z = umbral_z + stop_extra

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if position == 0:
            puede_largo = (zi < -umbral_z) and baja_liquidez[i] and filtro_mecanismo[i]
            puede_corto = (zi > umbral_z) and baja_liquidez[i] and filtro_mecanismo[i]

            if puede_largo:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif puede_corto:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            reversion = zi >= 0.0
            tiempo_agotado = bars_in_pos >= max_barras
            stop_ampliacion = zi < -stop_z
            if reversion or tiempo_agotado or stop_ampliacion:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            reversion = zi <= 0.0
            tiempo_agotado = bars_in_pos >= max_barras
            stop_ampliacion = zi > stop_z
            if reversion or tiempo_agotado or stop_ampliacion:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto