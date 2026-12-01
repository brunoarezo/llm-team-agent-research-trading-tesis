import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "acum_n": (3, 30, "int"),      # ventana de retorno acumulado corto (barras)
    "vol_n": (10, 60, "int"),      # ventana de volatilidad para normalizar el retorno
    "z_n": (20, 150, "int"),       # ventana del z-score del spread y de la correlacion
    "z_in": (1.0, 3.0, "float"),   # umbral de entrada en sigmas del z-score
    "corr_min": (0.2, 0.9, "float"),  # correlacion minima de retornos para operar
}


def _score(df, acum_n, vol_n):
    # retorno logaritmico acumulado de acum_n barras, en unidades de sigma
    # (normalizado por la volatilidad de vol_n barras escalada a acum_n barras)
    ret = np.log(df["close"]).diff()
    acum = ret.rolling(acum_n).sum()
    vol = ret.rolling(vol_n).std()
    score = acum / (vol * math.sqrt(acum_n))
    return ret, score


def indicators(df_a, df_b, acum_n, vol_n, z_n, z_in, corr_min):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_a, score_a = _score(a, acum_n, vol_n)
    ret_b, score_b = _score(b, acum_n, vol_n)

    spread = score_a - score_b
    spread_mean = spread.rolling(z_n).mean()
    spread_std = spread.rolling(z_n).std()
    z = (spread - spread_mean) / spread_std

    corr = ret_a.rolling(z_n).corr(ret_b)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "score_a": score_a,
            "score_b": score_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "corr": corr,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, acum_n, vol_n, z_n, z_in, corr_min):
    ind = indicators(df_a, df_b, acum_n, vol_n, z_n, z_in, corr_min)
    idx = ind.index

    z_vals = ind["z"].values
    corr_vals = ind["corr"].values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_stop = z_in + 1.0   # profundizacion del z-score en contra: la absorcion ha fallado
    hold_max = 48         # barras maximas en posicion si no ha revertido

    state = 0        # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    n = len(idx)
    for i in range(n):
        zi = z_vals[i]
        ci = corr_vals[i]

        if np.isnan(zi):
            continue

        regime_ok = (not np.isnan(ci)) and (ci > corr_min)
        exited_this_bar = False

        if state == 1:
            bars_in_pos += 1
            if zi >= 0.0 or zi < -z_stop or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
                exited_this_bar = True
        elif state == -1:
            bars_in_pos += 1
            if zi <= 0.0 or zi > z_stop or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0
                exited_this_bar = True

        if state == 0 and not exited_this_bar:
            if zi < -z_in and regime_ok:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_in and regime_ok:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto