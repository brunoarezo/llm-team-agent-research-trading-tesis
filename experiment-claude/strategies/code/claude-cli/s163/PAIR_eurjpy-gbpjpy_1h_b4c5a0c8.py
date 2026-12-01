import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (24, 240, "int"),
    "k_choque": (1, 12, "int"),
    "choque_pct": (50.0, 95.0, "float"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
}

# Barras maximas en posicion (1h): el error de replicacion se corrige en
# horas, no en dias; no es un parametro libre porque no describe el
# desalineamiento del spread sino un limite de paciencia fijo.
HOLD_MAX_BARRAS = 24


def _construir_indicadores(df_a, df_b, ventana, k_choque, choque_pct):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    media_r = r.rolling(ventana, min_periods=ventana).mean()
    desv_r = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media_r) / desv_r

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    # medida de choque: suma de valores absolutos de los retornos de cada
    # pata en las ultimas k_choque barras (magnitud del movimiento comun)
    choque_a = ret_a.abs().rolling(k_choque, min_periods=k_choque).sum()
    choque_b = ret_b.abs().rolling(k_choque, min_periods=k_choque).sum()
    choque = choque_a + choque_b

    # umbral movil: percentil choque_pct de esa misma medida dentro de la
    # ventana de lookback, usando solo datos hasta la barra actual
    umbral_choque = choque.rolling(ventana, min_periods=ventana).quantile(
        choque_pct / 100.0
    )

    # mismo signo en ambas patas durante las ultimas k_choque barras: el
    # choque es del yen (comun), no una divergencia euro/libra
    suma_a = ret_a.rolling(k_choque, min_periods=k_choque).sum()
    suma_b = ret_b.rolling(k_choque, min_periods=k_choque).sum()
    mismo_signo = (suma_a * suma_b) > 0

    origen_yen = mismo_signo & (choque >= umbral_choque)

    return pd.DataFrame(
        {
            "log_eurjpy": log_a,
            "log_gbpjpy": log_b,
            "r": r,
            "media_r": media_r,
            "desv_r": desv_r,
            "z": z,
            "choque": choque,
            "umbral_choque": umbral_choque,
            "origen_yen": origen_yen,
        },
        index=idx,
    )


def indicators(df_a, df_b, ventana, k_choque, choque_pct, z_in, z_out):
    return _construir_indicadores(df_a, df_b, ventana, k_choque, choque_pct)


def generate_signals(df_a, df_b, ventana, k_choque, choque_pct, z_in, z_out):
    ind = _construir_indicadores(df_a, df_b, ventana, k_choque, choque_pct)
    idx = ind.index

    z = ind["z"].to_numpy()
    origen_yen = ind["origen_yen"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread (long eurjpy / short gbpjpy),
    # -1 = corto spread (short eurjpy / long gbpjpy)
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if math.isnan(zi):
            continue

        if estado == 0:
            if origen_yen[i] and zi < -z_in:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif origen_yen[i] and zi > z_in:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= HOLD_MAX_BARRAS:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= HOLD_MAX_BARRAS:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto