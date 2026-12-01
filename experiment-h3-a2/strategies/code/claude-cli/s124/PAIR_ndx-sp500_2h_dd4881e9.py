import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "stop_pct": (0.01, 0.10, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _atr_pct(df, atr_n):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr / df["close"]


def indicators(df_a, df_b, atr_n, n_z, z_in, z_out, stop_pct):
    atr_pct_a = _atr_pct(df_a, atr_n)
    atr_pct_b = _atr_pct(df_b, atr_n)

    r = atr_pct_a / atr_pct_b
    media_r = r.rolling(n_z, min_periods=n_z).mean()
    desv_r = r.rolling(n_z, min_periods=n_z).std()
    z = (r - media_r) / desv_r

    log_ret_a = np.log(df_a["close"] / df_a["close"].shift(n_z))
    log_ret_b = np.log(df_b["close"] / df_b["close"].shift(n_z))
    residuo = log_ret_a - log_ret_b

    out = pd.DataFrame(index=df_a.index)
    out["atr_pct_a"] = atr_pct_a
    out["atr_pct_b"] = atr_pct_b
    out["r"] = r
    out["media_r"] = media_r
    out["desv_r"] = desv_r
    out["z"] = z
    out["residuo"] = residuo
    return out


def generate_signals(df_a, df_b, atr_n, n_z, z_in, z_out, stop_pct):
    ind = indicators(df_a, df_b, atr_n, n_z, z_in, z_out, stop_pct)
    z = ind["z"]
    residuo = ind["residuo"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    log_a = np.log(df_a["close"].values)
    log_b = np.log(df_b["close"].values)
    z_vals = z.values
    residuo_vals = residuo.values

    position = 0  # 0 flat, 1 largo spread (largo a / corto b), -1 corto spread
    entry_bar = -1
    entry_rel_log = 0.0

    for i in range(n):
        zi = z_vals[i]
        ri = residuo_vals[i]

        if np.isnan(zi) or np.isnan(ri):
            continue

        if position == 0:
            if zi <= -z_in and ri < 0:
                position = 1
                entry_bar = i
                entry_rel_log = log_a[i] - log_b[i]
                entradas_largo.iloc[i] = True
            elif zi >= z_in and ri > 0:
                position = -1
                entry_bar = i
                entry_rel_log = log_a[i] - log_b[i]
                entradas_corto.iloc[i] = True

        elif position == 1:
            rel_log_now = log_a[i] - log_b[i]
            adverso = entry_rel_log - rel_log_now
            salir = (zi >= -z_out) or ((i - entry_bar) >= n_z) or (adverso >= stop_pct)
            if salir:
                salidas_largo.iloc[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            rel_log_now = log_a[i] - log_b[i]
            adverso = rel_log_now - entry_rel_log
            salir = (zi <= z_out) or ((i - entry_bar) >= n_z) or (adverso >= stop_pct)
            if salir:
                salidas_corto.iloc[i] = True
                position = 0
                entry_bar = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto