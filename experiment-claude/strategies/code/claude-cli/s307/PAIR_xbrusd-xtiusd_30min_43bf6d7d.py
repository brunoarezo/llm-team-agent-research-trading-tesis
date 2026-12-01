import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 96, "int"),
    "vol_pctl": (0.70, 0.95, "float"),
}


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_pctl):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    m = s.rolling(lookback, min_periods=lookback).mean()
    d = s.rolling(lookback, min_periods=lookback).std()
    z = (s - m) / d.replace(0.0, np.nan)

    # retornos del spread y volatilidad realizada conjunta reciente
    s_ret = s.diff()
    vol_real = s_ret.rolling(lookback, min_periods=lookback).std()

    # percentil de la volatilidad realizada dentro de las ultimas 500 barras
    vol_rank = vol_real.rolling(500, min_periods=lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = m
    out["desv"] = d
    out["z"] = z
    out["vol_real"] = vol_real
    out["vol_rank"] = vol_rank

    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_pctl):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, vol_pctl)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valido = z.notna() & vol_rank.notna()
    filtro_vol = vol_rank < vol_pctl

    cond_barato = valido & filtro_vol & (z < -z_entrada)
    cond_caro = valido & filtro_vol & (z > z_entrada)
    cond_cierre = valido & (z.abs() < z_salida)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values
    cond_cierre_vals = cond_cierre.values
    valido_vals = valido.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 0:
            if cond_barato_vals[i]:
                posicion = 1
                barras_en_pos = 0
                el[i] = True
            elif cond_caro_vals[i]:
                posicion = -1
                barras_en_pos = 0
                ec[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if cond_cierre_vals[i] or barras_en_pos >= hold_max:
                posicion = 0
                barras_en_pos = 0
                sl[i] = True
        elif posicion == -1:
            barras_en_pos += 1
            if cond_cierre_vals[i] or barras_en_pos >= hold_max:
                posicion = 0
                barras_en_pos = 0
                sc[i] = True

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto