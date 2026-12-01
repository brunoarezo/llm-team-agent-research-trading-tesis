import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (10, 90, "int"),
    "z_slack": (0.0, 1.0, "float"),
}


def indicators(df_a, df_b, z_win, z_entry, hold_max, z_slack):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=z_win, min_periods=z_win).mean()
    desv = ratio.rolling(window=z_win, min_periods=z_win).std(ddof=0)
    zscore = (ratio - media) / desv
    zscore = zscore.where(desv > 0, np.nan)
    z_prev = zscore.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["z_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, z_win, z_entry, hold_max, z_slack):
    ind = indicators(df_a, df_b, z_win, z_entry, hold_max, z_slack)
    zscore = ind["zscore"]
    z_prev = ind["z_prev"]

    valido = zscore.notna() & z_prev.notna()

    # No apilar: exigir que la barra anterior no fuese ya más extrema
    # (con margen z_slack) que la actual, en el mismo sentido.
    no_apilar_largo = z_prev <= (zscore + z_slack)
    no_apilar_corto = z_prev >= (zscore - z_slack)

    entradas_largo = valido & (zscore < -z_entry) & no_apilar_largo
    entradas_corto = valido & (zscore > z_entry) & no_apilar_corto

    # Asegurar exclusividad estricta entre entradas
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    # Salida por cruce de cero: cuando el signo del z-score cambia respecto
    # a la barra previa (semi-reversión al centro).
    cruce_hacia_arriba = valido & (z_prev < 0) & (zscore >= 0)
    cruce_hacia_abajo = valido & (z_prev > 0) & (zscore <= 0)

    salidas_largo = cruce_hacia_arriba.copy()
    salidas_corto = cruce_hacia_abajo.copy()

    # Salida temporal por hold_max barras desde la entrada más reciente,
    # calculada solo con información pasada/actual (sin mirar al futuro).
    n = len(df_a)
    barras_desde_entrada_largo = np.full(n, np.nan)
    barras_desde_entrada_corto = np.full(n, np.nan)

    el = entradas_largo.to_numpy()
    ec = entradas_corto.to_numpy()
    sl = salidas_largo.to_numpy()
    sc = salidas_corto.to_numpy()

    en_pos_largo = False
    contador_largo = 0
    en_pos_corto = False
    contador_corto = 0

    salida_tiempo_largo = np.zeros(n, dtype=bool)
    salida_tiempo_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_pos_largo:
            contador_largo += 1
            if sl[i] or contador_largo >= hold_max:
                if (not sl[i]) and contador_largo >= hold_max:
                    salida_tiempo_largo[i] = True
                en_pos_largo = False
                contador_largo = 0

        if en_pos_corto:
            contador_corto += 1
            if sc[i] or contador_corto >= hold_max:
                if (not sc[i]) and contador_corto >= hold_max:
                    salida_tiempo_corto[i] = True
                en_pos_corto = False
                contador_corto = 0

        if (not en_pos_largo) and el[i]:
            en_pos_largo = True
            contador_largo = 0

        if (not en_pos_corto) and ec[i]:
            en_pos_corto = True
            contador_corto = 0

    salidas_largo = salidas_largo | pd.Series(salida_tiempo_largo, index=df_a.index)
    salidas_corto = salidas_corto | pd.Series(salida_tiempo_corto, index=df_a.index)

    # Exclusividad final entre las cuatro series
    entradas_largo = entradas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    conflicto_ls = entradas_largo & salidas_corto
    salidas_corto = salidas_corto & ~conflicto_ls
    conflicto_cs = entradas_corto & salidas_largo
    salidas_largo = salidas_largo & ~conflicto_cs

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto