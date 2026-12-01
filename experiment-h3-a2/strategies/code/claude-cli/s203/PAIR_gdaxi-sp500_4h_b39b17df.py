import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (5, 40, "int"),
    "z_n": (20, 120, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "disp_min": (0.5, 2.5, "float"),
}


def indicators(df_a, df_b, ret_n, z_n, z_in, z_out, disp_min):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    diff_ret = log_ret_a - log_ret_b

    s = diff_ret.rolling(window=ret_n, min_periods=ret_n).sum()

    mean_s = s.rolling(window=z_n, min_periods=z_n).mean()
    std_s = s.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    std_s_safe = std_s.where(std_s > 0)

    z = (s - mean_s) / std_s_safe

    disp_hist_window = int(z_n * 4)
    disp_median_hist = std_s.rolling(
        window=disp_hist_window, min_periods=disp_hist_window
    ).median()
    disp_median_hist_safe = disp_median_hist.where(disp_median_hist > 0)
    disp_ratio = std_s / disp_median_hist_safe

    out = pd.DataFrame(index=df_a.index)
    out["log_ret_a"] = log_ret_a
    out["log_ret_b"] = log_ret_b
    out["diff_ret"] = diff_ret
    out["s"] = s
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["disp_median_hist"] = disp_median_hist
    out["disp_ratio"] = disp_ratio

    return out


def generate_signals(df_a, df_b, ret_n, z_n, z_in, z_out, disp_min):
    ind = indicators(df_a, df_b, ret_n, z_n, z_in, z_out, disp_min)

    z = ind["z"]
    disp_ratio = ind["disp_ratio"]

    valid = z.notna() & disp_ratio.notna()
    disp_ok = disp_ratio >= disp_min

    cheap = valid & disp_ok & (z < -z_in)
    expensive = valid & disp_ok & (z > z_in)
    exit_zone = valid & (z.abs() < z_out)

    hold_max = int(z_n * 3)

    idx = df_a.index
    n = len(idx)

    valid_list = valid.tolist()
    cheap_list = cheap.tolist()
    expensive_list = expensive.tolist()
    exit_list = exit_zone.tolist()

    long_entry = [False] * n
    long_exit = [False] * n
    short_entry = [False] * n
    short_exit = [False] * n

    position = 0
    bars_in_pos = 0

    for i in range(n):
        if not valid_list[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if cheap_list[i]:
                long_entry[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_list[i]:
                short_entry[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_list[i] or bars_in_pos >= hold_max:
                long_exit[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_list[i] or bars_in_pos >= hold_max:
                short_exit[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entry, index=idx, dtype=bool)
    salidas_largo = pd.Series(long_exit, index=idx, dtype=bool)
    entradas_corto = pd.Series(short_entry, index=idx, dtype=bool)
    salidas_corto = pd.Series(short_exit, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto