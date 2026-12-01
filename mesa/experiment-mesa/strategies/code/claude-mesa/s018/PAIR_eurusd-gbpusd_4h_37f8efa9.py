import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (12, 72, "int"),
    "k": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, w, k):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_e = log_a - log_a.shift(w)
    r_g = log_b - log_b.shift(w)

    diff_log_1bar = log_a.diff(1) - log_b.diff(1)

    mu = diff_log_1bar.rolling(500).mean()
    s = diff_log_1bar.rolling(500).std()

    d = (r_e - r_g) - w * mu

    threshold = k * s * math.sqrt(w)

    ret_a_1bar = log_a.diff(1)
    ret_b_1bar = log_b.diff(1)
    vol_a = ret_a_1bar.rolling(500).std()
    vol_b = ret_b_1bar.rolling(500).std()

    inv_vol_a = 1.0 / vol_a.replace(0, np.nan)
    inv_vol_b = 1.0 / vol_b.replace(0, np.nan)
    norm = inv_vol_a.abs() + inv_vol_b.abs()
    weight_a = inv_vol_a / norm
    weight_b = inv_vol_b / norm

    is_midnight = pd.Series(df_a.index.hour == 0, index=df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["r_e"] = r_e
    out["r_g"] = r_g
    out["mu"] = mu
    out["s"] = s
    out["d"] = d
    out["threshold"] = threshold
    out["weight_a"] = weight_a
    out["weight_b"] = weight_b
    out["is_midnight"] = is_midnight

    return out


def generate_signals(df_a, df_b, w, k):
    ind = indicators(df_a, df_b, w, k)

    d = ind["d"]
    threshold = ind["threshold"]
    is_midnight = ind["is_midnight"]

    n = len(d)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    valid = d.notna() & threshold.notna()

    cheap_raw = valid & (d < -threshold)
    expensive_raw = valid & (d > threshold)

    cheap = pd.Series(False, index=df_a.index)
    expensive = pd.Series(False, index=df_a.index)

    idx = df_a.index
    for i in range(n):
        if not (cheap_raw.iloc[i] or expensive_raw.iloc[i]):
            continue
        j = i
        # si la barra es medianoche, trasladar a la siguiente barra operable
        # mientras la condicion siga cumpliendose en esa barra
        while j < n and bool(is_midnight.iloc[j]):
            j += 1
            if j >= n:
                break
            if cheap_raw.iloc[i]:
                if not (valid.iloc[j] and d.iloc[j] < -threshold.iloc[j]):
                    j = None
                    break
            else:
                if not (valid.iloc[j] and d.iloc[j] > threshold.iloc[j]):
                    j = None
                    break
        if j is None or j >= n:
            continue
        if cheap_raw.iloc[i]:
            cheap.iloc[j] = True
        else:
            expensive.iloc[j] = True

    in_position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    entry_d = None
    bars_in_pos = 0
    max_hold = 0.5 * w
    reversion_frac = 0.30
    stop_mult = 2.0

    for i in range(n):
        midnight_now = bool(is_midnight.iloc[i])

        if in_position != 0:
            bars_in_pos += 1
            cur_d = d.iloc[i]
            exit_now = False
            if pd.notna(cur_d) and entry_d is not None and entry_d != 0:
                if abs(cur_d) <= reversion_frac * abs(entry_d):
                    exit_now = True
                if abs(cur_d) >= stop_mult * abs(entry_d):
                    exit_now = True
            if bars_in_pos >= max_hold:
                exit_now = True

            if exit_now and not midnight_now:
                if in_position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                in_position = 0
                entry_d = None
                bars_in_pos = 0
            elif exit_now and midnight_now:
                # salida se traslada a la siguiente barra, se mantiene el flag
                pass

        if in_position == 0:
            if cheap.iloc[i] and not midnight_now:
                entries_long.iloc[i] = True
                in_position = 1
                entry_d = d.iloc[i]
                bars_in_pos = 0
            elif expensive.iloc[i] and not midnight_now:
                entries_short.iloc[i] = True
                in_position = -1
                entry_d = d.iloc[i]
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short