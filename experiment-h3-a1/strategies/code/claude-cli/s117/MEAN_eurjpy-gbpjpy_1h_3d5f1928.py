import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_win": (4, 48, "int"),
    "vol_win": (20, 150, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (6, 48, "int"),
}


def indicators(df_a, df_b, ret_win, vol_win, z_entrada, z_salida, hold_max):
    close_eur = df_a["close"]
    close_gbp = df_b["close"]

    log_eur = np.log(close_eur)
    log_gbp = np.log(close_gbp)

    r_eur = log_eur - log_eur.shift(ret_win)
    r_gbp = log_gbp - log_gbp.shift(ret_win)

    d = r_eur - r_gbp
    vol_d = d.rolling(vol_win, min_periods=vol_win).std(ddof=0)
    z = d / vol_d

    # Filtro de volatilidad de yen: ATR de eurjpy por encima de su mediana móvil
    high_eur = df_a["high"]
    low_eur = df_a["low"]
    prev_close_eur = close_eur.shift(1)
    tr = pd.concat(
        [
            high_eur - low_eur,
            (high_eur - prev_close_eur).abs(),
            (low_eur - prev_close_eur).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_n = max(4, ret_win)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    med_win = vol_win
    atr_mediana = atr.rolling(med_win, min_periods=med_win).median()
    filtro_vol_alta = atr > atr_mediana

    z_stop = z_entrada + 1.5

    out = pd.DataFrame(index=df_a.index)
    out["r_eur"] = r_eur
    out["r_gbp"] = r_gbp
    out["d"] = d
    out["vol_d"] = vol_d
    out["z"] = z
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["filtro_vol_alta"] = filtro_vol_alta
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["z_stop"] = z_stop
    return out


def generate_signals(df_a, df_b, ret_win, vol_win, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ret_win, vol_win, z_entrada, z_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)
    filtro = ind["filtro_vol_alta"].fillna(False)
    z_stop = ind["z_stop"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & z_prev.notna()

    cruce_bajo = valid & (z < -z_entrada) & (z_prev >= -z_entrada)
    cruce_alto = valid & (z > z_entrada) & (z_prev <= z_entrada)

    entrada_largo_raw = cruce_bajo & filtro
    entrada_corto_raw = cruce_alto & filtro

    conflicto = entrada_largo_raw & entrada_corto_raw
    entrada_largo_raw = entrada_largo_raw & ~conflicto
    entrada_corto_raw = entrada_corto_raw & ~conflicto

    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()
    entrada_largo_vals = entrada_largo_raw.to_numpy()
    entrada_corto_vals = entrada_corto_raw.to_numpy()
    z_stop_vals = z_stop.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    posicion = 0  # 1 = largo spread, -1 = corto spread, 0 = plano
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if valid_vals[i]:
                zi = z_vals[i]
                if abs(zi) <= z_salida or abs(zi) >= z_stop_vals[i]:
                    salir = True
            if not salir and barras_en_pos >= hold_max:
                salir = True
            if salir:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if valid_vals[i]:
                zi = z_vals[i]
                if abs(zi) <= z_salida or abs(zi) >= z_stop_vals[i]:
                    salir = True
            if not salir and barras_en_pos >= hold_max:
                salir = True
            if salir:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entrada_largo_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entrada_corto_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto