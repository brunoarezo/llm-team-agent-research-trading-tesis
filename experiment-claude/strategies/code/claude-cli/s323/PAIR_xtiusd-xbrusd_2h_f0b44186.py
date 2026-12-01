import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ret_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "z_entry": (0.5, 4.0, "float"),
    "z_exit": (0.1, 2.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _ret_norm(df, ret_n, atr_n):
    log_ret = np.log(df["close"] / df["close"].shift(ret_n))
    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    atr_pct = (atr / df["close"]).replace(0.0, np.nan)
    return log_ret / atr_pct


def _common_frame(df_a, df_b, ret_n, atr_n):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_norm_a = _ret_norm(a, ret_n, atr_n)
    ret_norm_b = _ret_norm(b, ret_n, atr_n)
    dislocation = ret_norm_a - ret_norm_b

    out = pd.DataFrame(index=idx)
    out["ret_norm_a"] = ret_norm_a
    out["ret_norm_b"] = ret_norm_b
    out["dislocation"] = dislocation
    return out


def indicators(df_a, df_b, ret_n, atr_n, z_entry, z_exit, hold_max):
    return _common_frame(df_a, df_b, ret_n, atr_n)


def generate_signals(df_a, df_b, ret_n, atr_n, z_entry, z_exit, hold_max):
    ind = _common_frame(df_a, df_b, ret_n, atr_n)
    dislocation = ind["dislocation"]
    idx = dislocation.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    disloc_vals = dislocation.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    for i in range(n):
        d = disloc_vals[i]
        valid = not np.isnan(d)

        if position == 0:
            if valid and d < -z_entry:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif valid and d > z_entry:
                entries_short[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            time_stop = bars_held >= hold_max
            reverted = valid and abs(d) < z_exit

            if position == 1:
                if reverted or time_stop:
                    exits_long[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if reverted or time_stop:
                    exits_short[i] = True
                    position = 0
                    bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto