import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_len": (3, 12, "int"),
    "drop_k": (1.0, 3.5, "float"),
    "beta_frac": (0.1, 0.7, "float"),
    "ema_len": (10, 60, "int"),
    "hold_bars": (10, 80, "int"),
}


def indicators(df_a, df_b, drop_len, drop_k, beta_frac, ema_len, hold_bars):
    # df_a = ethusd, df_b = btcusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_close_a = np.log(close_a)
    log_close_b = np.log(close_b)

    ret_cum_a = log_close_a - log_close_a.shift(drop_len)
    ret_cum_b = log_close_b - log_close_b.shift(drop_len)

    vol_len = max(drop_len * 5, 20)
    std_ret_a = ret_cum_a.rolling(vol_len).std()

    drop_threshold = -drop_k * std_ret_a
    is_drop = ret_cum_a < drop_threshold

    # juez externo: btcusd cayó proporcionalmente mucho menos que ethusd
    info_confirm = ret_cum_b > (beta_frac * ret_cum_a)

    prev_drop_low = df_a["low"].shift(1).rolling(drop_len).min()
    min_not_broken = df_a["low"] >= prev_drop_low

    bar_range = (df_a["high"] - df_a["low"]).replace(0, np.nan)
    close_position = (df_a["close"] - df_a["low"]) / bar_range
    close_upper_third = close_position >= (2.0 / 3.0)

    cascade_end = min_not_broken & close_upper_third

    ema_a = close_a.ewm(span=ema_len, adjust=False).mean()

    entry_condition = is_drop & info_confirm & cascade_end

    out = pd.DataFrame(index=df_a.index)
    out["ret_cum_a"] = ret_cum_a
    out["ret_cum_b"] = ret_cum_b
    out["std_ret_a"] = std_ret_a
    out["drop_threshold"] = drop_threshold
    out["is_drop"] = is_drop
    out["info_confirm"] = info_confirm
    out["prev_drop_low"] = prev_drop_low
    out["min_not_broken"] = min_not_broken
    out["close_position"] = close_position
    out["close_upper_third"] = close_upper_third
    out["cascade_end"] = cascade_end
    out["ema_a"] = ema_a
    out["entry_condition"] = entry_condition
    return out


def generate_signals(df_a, df_b, drop_len, drop_k, beta_frac, ema_len, hold_bars):
    ind = indicators(df_a, df_b, drop_len, drop_k, beta_frac, ema_len, hold_bars)

    entry_signal = ind["entry_condition"].fillna(False)

    close_a = df_a["close"]
    ema_a = ind["ema_a"]
    stop_level_at_entry = ind["prev_drop_low"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)

    in_position = False
    entry_idx = -1
    entry_ema = np.nan
    entry_stop = np.nan

    close_vals = close_a.values
    ema_vals = ema_a.values
    stop_vals = stop_level_at_entry.values
    entry_vals = entry_signal.values

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i] and not np.isnan(ema_vals[i]) and not np.isnan(stop_vals[i]):
                in_position = True
                entry_idx = i
                entry_ema = ema_vals[i]
                entry_stop = stop_vals[i]
                entradas_arr[i] = True
        else:
            bars_held = i - entry_idx
            hit_target = close_vals[i] > entry_ema
            hit_stop = close_vals[i] < entry_stop
            hit_time = bars_held >= hold_bars

            if hit_target or hit_stop or hit_time:
                salidas_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_ema = np.nan
                entry_stop = np.nan

    entradas_largo = pd.Series(entradas_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_arr, index=df_a.index)

    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto