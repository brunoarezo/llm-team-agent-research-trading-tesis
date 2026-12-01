import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (60, 400, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_larga, k_banda, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    s = np.log(close_a) - np.log(close_b)

    mu = s.rolling(window=ventana_larga, min_periods=ventana_larga).mean().shift(1)
    sd = s.rolling(window=ventana_larga, min_periods=ventana_larga).std().shift(1)

    dev = s - mu
    z = dev / sd

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["mu"] = mu
    out["sd"] = sd
    out["dev"] = dev
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_larga, k_banda, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, k_banda, hold_max)
    idx = ind.index

    dev = ind["dev"]
    z = ind["z"]

    valid = z.notna()

    raw_entry_long = valid & (z <= -k_banda)
    raw_entry_short = valid & (z >= k_banda)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    dev_vals = dev.values
    raw_long_vals = raw_entry_long.values
    raw_short_vals = raw_entry_short.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0
    prev_dev = np.nan

    for i in range(n):
        d = dev_vals[i]

        if position == 0:
            if raw_long_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            if not np.isnan(d) and not np.isnan(prev_dev):
                if position == 1 and prev_dev < 0 and d >= 0:
                    exit_now = True
                elif position == -1 and prev_dev > 0 and d <= 0:
                    exit_now = True

            if not exit_now and bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if not np.isnan(d):
            prev_dev = d

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto