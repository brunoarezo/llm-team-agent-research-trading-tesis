import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 300, "int"),          # barras de 2h para media/std del spread (~120 = 3-4 semanas)
    "umbral_entrada": (1.0, 3.0, "float"), # |z| para abrir posicion
    "umbral_salida": (0.1, 1.0, "float"),  # |z| por debajo del cual se cierra por reversion
    "horizonte_max": (4, 30, "int"),       # barras maximas en posicion (12 = 1 dia de 2h)
    "stop_z": (2.0, 5.0, "float"),         # |z| por encima del cual se corta la posicion por stop
}

_HORAS_EUROPA = (8, 10, 12, 14)


def _spread_zscore(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()
    std_seguro = std.replace(0.0, np.nan)
    z = (spread - media) / std_seguro

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["z"] = z
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, horizonte_max, stop_z):
    return _spread_zscore(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, horizonte_max, stop_z):
    ind = _spread_zscore(df_a, df_b, ventana)
    z = ind["z"]
    idx = ind.index
    horas = idx.hour

    ventana_horaria = pd.Series(np.isin(horas, _HORAS_EUROPA), index=idx)

    cond_entrada_largo_raw = (z < -umbral_entrada) & ventana_horaria & z.notna()
    cond_entrada_corto_raw = (z > umbral_entrada) & ventana_horaria & z.notna()
    cond_salida_reversion = z.abs() < umbral_salida
    cond_stop = z.abs() > stop_z

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    entrada_largo_raw = cond_entrada_largo_raw.to_numpy()
    entrada_corto_raw = cond_entrada_corto_raw.to_numpy()
    salida_reversion = cond_salida_reversion.to_numpy()
    salida_stop = cond_stop.to_numpy()
    z_valida = z.notna().to_numpy()

    estado = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    barras_en_pos = 0

    for i in range(n):
        if estado == 0:
            if entrada_largo_raw[i]:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif entrada_corto_raw[i]:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            debe_salir = False
            if z_valida[i] and (salida_reversion[i] or salida_stop[i]):
                debe_salir = True
            elif barras_en_pos >= horizonte_max:
                debe_salir = True

            if debe_salir:
                if estado == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto