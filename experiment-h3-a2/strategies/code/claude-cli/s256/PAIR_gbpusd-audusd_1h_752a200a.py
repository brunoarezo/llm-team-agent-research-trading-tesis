import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (24, 240, "int"),        # ventana larga para media/desviación del spread (también define el hold_max)
    "ratio_vol": (0.5, 2.5, "float"),  # umbral de estabilidad: std corta debe ser < ratio_vol * std larga
    "disloc_n": (5, 60, "int"),       # ventana para medir el retorno de cada pata (filtro de una sola pata)
    "z_entrada": (1.0, 3.0, "float"), # umbral de entrada en z-score
    "z_stop": (2.5, 5.5, "float"),    # umbral de stop en z-score (régimen, no dislocación)
}


def indicators(df_a, df_b, ma_n, ratio_vol, disloc_n, z_entrada, z_stop):
    ma_n = int(ma_n)
    disloc_n = int(disloc_n)
    short_n = max(2, ma_n // 4)

    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean_long = spread.rolling(ma_n).mean()
    std_long = spread.rolling(ma_n).std()
    std_short = spread.rolling(short_n).std()

    z = (spread - mean_long) / std_long
    z = z.replace([np.inf, -np.inf], np.nan)

    stability_ratio = std_short / std_long
    stability_ratio = stability_ratio.replace([np.inf, -np.inf], np.nan)
    stable = stability_ratio < ratio_vol

    ret_a = close_a.pct_change(disloc_n)
    ret_b = close_b.pct_change(disloc_n)

    single_leg = (ret_a.abs() >= 2.0 * ret_b.abs()) | (ret_b.abs() >= 2.0 * ret_a.abs())

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_long"] = mean_long
    out["std_long"] = std_long
    out["std_short"] = std_short
    out["z"] = z
    out["stability_ratio"] = stability_ratio
    out["stable"] = stable
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["single_leg"] = single_leg

    return out


def generate_signals(df_a, df_b, ma_n, ratio_vol, disloc_n, z_entrada, z_stop):
    ma_n = int(ma_n)
    hold_max = ma_n * 2

    ind = indicators(df_a, df_b, ma_n, ratio_vol, disloc_n, z_entrada, z_stop)

    z = ind["z"]
    stable = ind["stable"].fillna(False)
    single_leg = ind["single_leg"].fillna(False)
    valid = z.notna()

    raw_long_entry = (z < -z_entrada) & stable & single_leg & valid
    raw_short_entry = (z > z_entrada) & stable & single_leg & valid

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    raw_long_vals = raw_long_entry.to_numpy()
    raw_short_vals = raw_short_entry.to_numpy()

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi)

        if state == 0:
            if raw_long_vals[i]:
                entradas_largo.iat[i] = True
                state = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entradas_corto.iat[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False
            if zi_valid:
                if abs(zi) < 0.4:
                    exit_now = True
                elif abs(zi) > z_stop:
                    exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                if state == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto