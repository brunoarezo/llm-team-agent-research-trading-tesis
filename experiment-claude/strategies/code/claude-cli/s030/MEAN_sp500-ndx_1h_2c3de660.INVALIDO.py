import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 200, "int"),
    "k": (2, 12, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "m_barras": (3, 30, "int"),
    "z_stop": (0.5, 3.0, "float"),
}


def _spread_stats(df_a, df_b, ventana, k):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_b) - np.log(close_a)
    ret_k = spread - spread.shift(k)

    roll_mean = ret_k.rolling(ventana, min_periods=ventana).mean()
    roll_std = ret_k.rolling(ventana, min_periods=ventana).std()
    z = (ret_k - roll_mean) / roll_std.replace(0.0, np.nan)

    # Bars de cierre de la sesión estadounidense (asume índices en UTC;
    # ajustar las horas si el feed usa otro huso horario).
    session_filter = pd.Series(idx.hour, index=idx).isin([19, 20])

    return spread, ret_k, roll_mean, roll_std, z, session_filter


def indicators(df_a, df_b, ventana, k, umbral_entrada, z_stop):
    spread, ret_k, roll_mean, roll_std, z, session_filter = _spread_stats(
        df_a, df_b, ventana, k
    )

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["ret_k"] = ret_k
    out["roll_mean"] = roll_mean
    out["roll_std"] = roll_std
    out["z"] = z
    out["umbral_largo"] = -umbral_entrada
    out["umbral_corto"] = umbral_entrada
    out["stop_largo"] = -(umbral_entrada + z_stop)
    out["stop_corto"] = umbral_entrada + z_stop
    out["session_filter"] = session_filter.astype(float)
    return out


def generate_signals(df_a, df_b, ventana, k, umbral_entrada, m_barras, z_stop):
    spread, ret_k, roll_mean, roll_std, z, session_filter = _spread_stats(
        df_a, df_b, ventana, k
    )
    idx = spread.index
    n = len(idx)

    long_entry = pd.Series(False, index=idx)
    long_exit = pd.Series(False, index=idx)
    short_entry = pd.Series(False, index=idx)
    short_exit = pd.Series(False, index=idx)

    z_vals = z.values
    ret_vals = ret_k.values
    sess_vals = session_filter.values

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_i = -1
    entry_z = 0.0
    entry_ret = 0.0

    for i in range(n):
        zi = z_vals[i]
        ri = ret_vals[i]
        if np.isnan(zi) or np.isnan(ri):
            continue

        if state == 0:
            if sess_vals[i] and zi <= -umbral_entrada:
                long_entry.iloc[i] = True
                state = 1
                entry_i = i
                entry_z = zi
                entry_ret = ri
            elif sess_vals[i] and zi >= umbral_entrada:
                short_entry.iloc[i] = True
                state = -1
                entry_i = i
                entry_z = zi
                entry_ret = ri

        elif state == 1:
            bars_held = i - entry_i
            reverted_half = ri >= entry_ret / 2.0
            stopped = zi <= entry_z - z_stop
            timed_out = bars_held >= m_barras
            if reverted_half or stopped or timed_out:
                long_exit.iloc[i] = True
                state = 0

        elif state == -1:
            bars_held = i - entry_i
            reverted_half = ri <= entry_ret / 2.0
            stopped = zi >= entry_z + z_stop
            timed_out = bars_held >= m_barras
            if reverted_half or stopped or timed_out:
                short_exit.iloc[i] = True
                state = 0

    return long_entry, long_exit, short_entry, short_exit