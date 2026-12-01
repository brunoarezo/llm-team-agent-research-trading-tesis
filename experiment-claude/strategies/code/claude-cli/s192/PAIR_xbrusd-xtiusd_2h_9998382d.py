import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (100, 400, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_lookback": (300, 1000, "int"),
    "hold_max": (20, 150, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, vol_lookback, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    mean_s = s.rolling(window=z_n, min_periods=z_n).mean()
    std_s = s.rolling(window=z_n, min_periods=z_n).std()
    z = (s - mean_s) / std_s

    # volatilidad del spread sobre la ventana z_n (rolling std ya calculada = std_s)
    # su percentil relativo dentro de vol_lookback barras pasadas (sin mirar al futuro)
    vol_rank = std_s.rolling(window=vol_lookback, min_periods=vol_lookback).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["mean_spread"] = mean_s
    out["std_spread"] = std_s
    out["zscore"] = z
    out["vol_rank"] = vol_rank

    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, vol_lookback, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, vol_lookback, hold_max)
    z = ind["zscore"]
    vol_rank = ind["vol_rank"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & vol_rank.notna()
    # dislocacion logistica real: volatilidad del spread en su decil superior => no arbitrar
    vol_ok = vol_rank <= 0.9

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if vol_ok_vals[i]:
                if zi < -z_in:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_in:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto