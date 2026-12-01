import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_win": (3, 30, "int"),
    "desv_win": (20, 150, "int"),
    "zd_entrada": (1.0, 3.5, "float"),
    "act_k": (1.2, 4.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ret_win, desv_win, zd_entrada, act_k, hold_max):
    # df_a = xagusd, df_b = xauusd
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]

    r_ag = np.log(close_a / close_a.shift(ret_win))
    r_au = np.log(close_b / close_b.shift(ret_win))

    d = r_ag - r_au
    desv_d = d.rolling(desv_win, min_periods=desv_win).std()
    zd = d / desv_d

    vol_media = vol_a.rolling(desv_win, min_periods=desv_win).mean()
    filtro_impacto = vol_a > (act_k * vol_media)

    out = pd.DataFrame(index=df_a.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["d"] = d
    out["desv_d"] = desv_d
    out["zd"] = zd
    out["vol_a"] = vol_a
    out["vol_media"] = vol_media
    out["filtro_impacto"] = filtro_impacto
    out["zd_entrada"] = zd_entrada
    out["zd_salida"] = zd_entrada / 2.0

    return out


def generate_signals(df_a, df_b, ret_win, desv_win, zd_entrada, act_k, hold_max):
    ind = indicators(df_a, df_b, ret_win, desv_win, zd_entrada, act_k, hold_max)
    zd = ind["zd"]
    filtro_impacto = ind["filtro_impacto"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    zd_salida = zd_entrada / 2.0

    valid = zd.notna() & filtro_impacto.notna()

    # condiciones crudas de entrada (spread barato -> largo; spread caro -> corto)
    cond_largo_raw = valid & (zd < -zd_entrada) & filtro_impacto
    cond_corto_raw = valid & (zd > zd_entrada) & filtro_impacto

    zd_vals = zd.values
    cond_largo_vals = cond_largo_raw.values
    cond_corto_vals = cond_corto_raw.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        z_i = zd_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            reversion = (not np.isnan(z_i)) and (z_i > -zd_salida)
            tiempo_agotado = barras_en_pos >= hold_max
            if reversion or tiempo_agotado:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            reversion = (not np.isnan(z_i)) and (z_i < zd_salida)
            tiempo_agotado = barras_en_pos >= hold_max
            if reversion or tiempo_agotado:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cond_largo_vals[i] and not cond_corto_vals[i]:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_vals[i] and not cond_largo_vals[i]:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto