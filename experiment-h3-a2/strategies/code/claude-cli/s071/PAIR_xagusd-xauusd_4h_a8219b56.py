import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (300, 1500, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "deriva_n": (10, 100, "int"),
    "deriva_max": (0.1, 2.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _calcular_spread_stats(df_a, df_b, ventana, deriva_n, deriva_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media_movil = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv_tipica = spread.rolling(window=ventana, min_periods=ventana).std()
    z_score = (spread - media_movil) / desv_tipica

    # Filtro de deriva: cuánto se ha movido el propio ancla (media_movil)
    # en las últimas deriva_n barras, en unidades de desv_tipica actual.
    media_movil_prev = media_movil.shift(deriva_n)
    deriva = (media_movil - media_movil_prev).abs()
    filtro_deriva_ok = (deriva < (deriva_max * desv_tipica)).fillna(False)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_movil": media_movil,
            "desv_tipica": desv_tipica,
            "z_score": z_score,
            "deriva": deriva,
            "filtro_deriva_ok": filtro_deriva_ok,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, deriva_n, deriva_max, hold_max):
    return _calcular_spread_stats(df_a, df_b, ventana, deriva_n, deriva_max)


def generate_signals(df_a, df_b, ventana, umbral_entrada, deriva_n, deriva_max, hold_max):
    stats = _calcular_spread_stats(df_a, df_b, ventana, deriva_n, deriva_max)
    idx = stats.index
    n = len(idx)

    z = stats["z_score"].to_numpy()
    ok = stats["filtro_deriva_ok"].to_numpy()
    valido = ~np.isnan(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    umbral_salida = 0.5
    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    barras_en_pos = 0

    for i in range(n):
        if not valido[i]:
            continue

        zi = z[i]
        oki = bool(ok[i])
        salio = False

        if position == 1:
            barras_en_pos += 1
            if (not oki) or abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                barras_en_pos = 0
                salio = True
        elif position == -1:
            barras_en_pos += 1
            if (not oki) or abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                barras_en_pos = 0
                salio = True

        if position == 0 and not salio:
            if oki and zi < -umbral_entrada:
                entradas_largo[i] = True
                position = 1
                barras_en_pos = 0
            elif oki and zi > umbral_entrada:
                entradas_corto[i] = True
                position = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto