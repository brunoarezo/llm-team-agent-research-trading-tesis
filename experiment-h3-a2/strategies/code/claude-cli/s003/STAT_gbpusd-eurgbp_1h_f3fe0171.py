import numpy as np
import pandas as pd

PARAM_SPACE = {
    "win": (10, 80, "int"),
    "z_len": (20, 200, "int"),
    "k": (1.0, 3.5, "float"),
    "stop_k": (2.5, 6.0, "float"),
    "max_hold": (5, 120, "int"),
}


def _spread(df_a, df_b, win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    cum_ret_a = ret_a.rolling(win).sum()
    cum_ret_b_neg = (-ret_b).rolling(win).sum()
    spread = cum_ret_a - cum_ret_b_neg
    return spread


def indicators(df_a, df_b, win, z_len, k, stop_k, max_hold):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread = _spread(df_a, df_b, win)
    mean = spread.rolling(z_len).mean()
    std = spread.rolling(z_len).std()
    zscore = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, win, z_len, k, stop_k, max_hold):
    ind = indicators(df_a, df_b, win, z_len, k, stop_k, max_hold)
    z = ind["zscore"]
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    entradas_largo = (z < -k) & z.notna()
    entradas_corto = (z > k) & z.notna()

    cross_zero = (
        z.notna()
        & z_prev.notna()
        & (np.sign(z) != np.sign(z_prev))
    )
    stop_hit = z.notna() & (z.abs() > stop_k)

    position = 0
    hold_count = 0
    out_entradas_largo = np.zeros(len(idx), dtype=bool)
    out_salidas_largo = np.zeros(len(idx), dtype=bool)
    out_entradas_corto = np.zeros(len(idx), dtype=bool)
    out_salidas_corto = np.zeros(len(idx), dtype=bool)

    z_vals = z.values
    cross_vals = cross_zero.values
    stop_vals = stop_hit.values

    for i in range(len(idx)):
        zi = z_vals[i]

        if position != 0:
            hold_count += 1
            exit_signal = False
            if not np.isnan(zi) and (cross_vals[i] or stop_vals[i]):
                exit_signal = True
            if hold_count >= max_hold:
                exit_signal = True

            if exit_signal:
                if position == 1:
                    out_salidas_largo[i] = True
                else:
                    out_salidas_corto[i] = True
                position = 0
                hold_count = 0

        if position == 0 and not np.isnan(zi):
            if zi < -k:
                out_entradas_largo[i] = True
                position = 1
                hold_count = 0
            elif zi > k:
                out_entradas_corto[i] = True
                position = -1
                hold_count = 0

    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto