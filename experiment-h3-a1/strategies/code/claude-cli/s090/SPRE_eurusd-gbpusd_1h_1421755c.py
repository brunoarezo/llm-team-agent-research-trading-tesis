import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (20, 100, "int"),
    "umbral": (1.0, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
    "exit_frac": (0.2, 1.5, "float"),
    "hora_fix": (0, 23, "int"),
}


def indicators(df_a, df_b, vol_n, umbral, hold_bars, exit_frac, hora_fix):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()
    d = ret_a - ret_b

    std_d = d.rolling(window=vol_n, min_periods=vol_n).std()
    d_norm = d / std_d

    is_fix_hour = pd.Series(idx.hour == hora_fix, index=idx)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "d": d,
            "std_d": std_d,
            "d_norm": d_norm,
            "is_fix_hour": is_fix_hour,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, vol_n, umbral, hold_bars, exit_frac, hora_fix):
    ind = indicators(df_a, df_b, vol_n, umbral, hold_bars, exit_frac, hora_fix)
    idx = ind.index
    n = len(idx)

    d = ind["d"].to_numpy()
    d_norm = ind["d_norm"].to_numpy()
    is_fix = ind["is_fix_hour"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread (largo A / corto B), -1 = corto spread
    entry_i = -1
    entry_d = 0.0
    cum_since_entry = 0.0

    for i in range(n):
        if position == 0:
            if is_fix[i] and not np.isnan(d_norm[i]):
                if d_norm[i] < -umbral:
                    entradas_largo[i] = True
                    position = 1
                    entry_i = i
                    entry_d = d[i]
                    cum_since_entry = 0.0
                elif d_norm[i] > umbral:
                    entradas_corto[i] = True
                    position = -1
                    entry_i = i
                    entry_d = d[i]
                    cum_since_entry = 0.0
        else:
            if not np.isnan(d[i]):
                cum_since_entry += d[i]

            bars_since_entry = i - entry_i
            time_exit = bars_since_entry >= hold_bars

            reversion_exit = False
            umbral_reversion = exit_frac * abs(entry_d)
            if position == 1 and cum_since_entry > umbral_reversion:
                reversion_exit = True
            elif position == -1 and cum_since_entry < -umbral_reversion:
                reversion_exit = True

            if time_exit or reversion_exit:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                entry_i = -1
                entry_d = 0.0
                cum_since_entry = 0.0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto