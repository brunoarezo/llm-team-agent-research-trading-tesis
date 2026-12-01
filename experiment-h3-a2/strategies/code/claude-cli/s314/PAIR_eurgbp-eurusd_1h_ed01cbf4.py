import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "s_entry": (1.0, 4.0, "float"),
    "s_stop": (3.0, 8.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _true_range_rel(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr / prev_close


def _spread(df_a, df_b, ventana):
    common_idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[common_idx]
    b = df_b.loc[common_idx]

    ret_a = a["close"] / a["close"].shift(ventana) - 1.0
    ret_b = b["close"] / b["close"].shift(ventana) - 1.0
    d = ret_a - ret_b

    atr_rel_a = _true_range_rel(a).rolling(window=ventana, min_periods=ventana).mean()
    atr_rel_b = _true_range_rel(b).rolling(window=ventana, min_periods=ventana).mean()
    denom = atr_rel_a + atr_rel_b

    s = d / denom.replace(0.0, np.nan)

    return common_idx, d, atr_rel_a, atr_rel_b, s


def indicators(df_a, df_b, ventana, s_entry, s_stop, hold_max):
    common_idx, d, atr_rel_a, atr_rel_b, s = _spread(df_a, df_b, ventana)

    out = pd.DataFrame(index=common_idx)
    out["ret_diff"] = d
    out["atr_rel_a"] = atr_rel_a
    out["atr_rel_b"] = atr_rel_b
    out["denom"] = atr_rel_a + atr_rel_b
    out["s"] = s
    out["s_entry"] = s_entry
    out["s_stop"] = s_stop
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, s_entry, s_stop, hold_max):
    common_idx, d, atr_rel_a, atr_rel_b, s = _spread(df_a, df_b, ventana)

    n = len(common_idx)
    entradas_largo = pd.Series(False, index=common_idx)
    salidas_largo = pd.Series(False, index=common_idx)
    entradas_corto = pd.Series(False, index=common_idx)
    salidas_corto = pd.Series(False, index=common_idx)

    s_vals = s.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        sv = s_vals[i]
        valid = not np.isnan(sv)

        if position == 0:
            if valid and sv <= -s_entry:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and sv >= s_entry:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            exit_now = False
            if valid and sv >= 0.0:
                exit_now = True
            elif valid and sv <= -s_stop:
                exit_now = True
            elif bars_in_pos >= hold_max:
                exit_now = True
            if exit_now:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_now = False
            if valid and sv <= 0.0:
                exit_now = True
            elif valid and sv >= s_stop:
                exit_now = True
            elif bars_in_pos >= hold_max:
                exit_now = True
            if exit_now:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto