import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (300, 900, "int"),      # ventana larga para media/desviación del spread log(brent/wti)
    "entry_z": (1.0, 3.0, "float"),  # umbral de entrada sobre el z-score del spread
    "disloc_k": (0.5, 3.0, "float"), # umbral (en desv. de 20 barras) de dislocación de una sola pata
    "salida_z": (0.1, 0.8, "float"), # |z| por debajo del cual se considera reversión completada
    "hold_max": (10, 150, "int"),    # barras máximas en posición antes de salida forzada
}

_DISLOC_WIN = 20  # ventana corta y fija para detectar la dislocación de la última barra por pata


def _compute_core(df_a, df_b, z_win):
    # df_a = xbrusd (Brent), df_b = xtiusd (WTI)
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(a)
    log_b = np.log(b)
    spread = log_a - log_b  # log(brent/wti)

    spread_mean = spread.rolling(z_win, min_periods=z_win).mean()
    spread_std = spread.rolling(z_win, min_periods=z_win).std(ddof=0)
    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    ret_a = log_a.diff()  # retorno última barra Brent
    ret_b = log_b.diff()  # retorno última barra WTI
    ret_diff = ret_b - ret_a  # >0 cuando WTI lidera al alza (o cae menos) frente a Brent

    diff_mean = ret_diff.rolling(_DISLOC_WIN, min_periods=_DISLOC_WIN).mean()
    diff_std = ret_diff.rolling(_DISLOC_WIN, min_periods=_DISLOC_WIN).std(ddof=0)
    diff_score = (ret_diff - diff_mean) / diff_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["log_brent"] = log_a
    out["log_wti"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["ret_brent"] = ret_a
    out["ret_wti"] = ret_b
    out["ret_diff"] = ret_diff
    out["diff_mean_20"] = diff_mean
    out["diff_std_20"] = diff_std
    out["diff_score"] = diff_score
    return out


def indicators(df_a, df_b, z_win, entry_z, disloc_k, salida_z, hold_max):
    return _compute_core(df_a, df_b, z_win)


def generate_signals(df_a, df_b, z_win, entry_z, disloc_k, salida_z, hold_max):
    core = _compute_core(df_a, df_b, z_win)
    idx = core.index
    n = len(idx)

    z = core["z"].to_numpy()
    diff_score = core["diff_score"].to_numpy()

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        di = diff_score[i]
        valid = not (math.isnan(zi) or math.isnan(di))

        if position == 0:
            if valid and zi < -entry_z and di > disloc_k:
                # spread barato y la dislocación viene de la pata WTI -> largo del spread
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and zi > entry_z and (-di) > disloc_k:
                # spread caro y la dislocación viene de la pata Brent -> corto del spread
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            z_reverted = (not math.isnan(zi)) and abs(zi) < salida_z
            time_out = bars_in_pos >= hold_max
            if position == 1 and (z_reverted or time_out):
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (z_reverted or time_out):
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto