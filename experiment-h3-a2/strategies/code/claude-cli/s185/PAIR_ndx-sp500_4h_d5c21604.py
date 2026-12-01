import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "lookback_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _vol_ratio_and_price_zscore(df_a, df_b, vol_n, lookback_n):
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    ret_a = log_close_a.diff()
    ret_b = log_close_b.diff()

    vol_a = ret_a.rolling(vol_n).std()
    vol_b = ret_b.rolling(vol_n).std()

    vol_ratio = vol_a / vol_b

    vol_ratio_mean = vol_ratio.rolling(lookback_n).mean()
    vol_ratio_std = vol_ratio.rolling(lookback_n).std()
    vol_ratio_z = (vol_ratio - vol_ratio_mean) / vol_ratio_std

    log_price_ratio = log_close_a - log_close_b
    price_ratio_mean = log_price_ratio.rolling(lookback_n).mean()
    price_ratio_std = log_price_ratio.rolling(lookback_n).std()
    price_ratio_z = (log_price_ratio - price_ratio_mean) / price_ratio_std

    return vol_ratio, vol_ratio_mean, vol_ratio_std, vol_ratio_z, log_price_ratio, price_ratio_mean, price_ratio_std, price_ratio_z


def indicators(df_a, df_b, vol_n, lookback_n, z_entry, z_exit, hold_max):
    (
        vol_ratio,
        vol_ratio_mean,
        vol_ratio_std,
        vol_ratio_z,
        log_price_ratio,
        price_ratio_mean,
        price_ratio_std,
        price_ratio_z,
    ) = _vol_ratio_and_price_zscore(df_a, df_b, vol_n, lookback_n)

    out = pd.DataFrame(index=df_a.index)
    out["vol_ratio"] = vol_ratio
    out["vol_ratio_mean"] = vol_ratio_mean
    out["vol_ratio_std"] = vol_ratio_std
    out["vol_ratio_z"] = vol_ratio_z
    out["log_price_ratio"] = log_price_ratio
    out["price_ratio_mean"] = price_ratio_mean
    out["price_ratio_std"] = price_ratio_std
    out["price_ratio_z"] = price_ratio_z
    return out


def generate_signals(df_a, df_b, vol_n, lookback_n, z_entry, z_exit, hold_max):
    (
        vol_ratio,
        vol_ratio_mean,
        vol_ratio_std,
        vol_ratio_z,
        log_price_ratio,
        price_ratio_mean,
        price_ratio_std,
        price_ratio_z,
    ) = _vol_ratio_and_price_zscore(df_a, df_b, vol_n, lookback_n)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    vol_z_vals = vol_ratio_z.to_numpy()
    price_z_vals = price_ratio_z.to_numpy()

    vol_dislocated_high = vol_z_vals > z_entry
    price_cheap = price_z_vals < 0.0
    exit_condition = np.abs(vol_z_vals) < z_exit

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if np.isnan(vol_z_vals[i]) or np.isnan(price_z_vals[i]):
            continue

        if position == 0:
            # Entrada largo spread: vol relativa de A disparada frente a B,
            # y el spread de precio está barato (por debajo de su media).
            if vol_dislocated_high[i] and price_cheap[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            # Entrada corto spread: caso simétrico, vol relativa de A hundida
            # frente a B (equivalente a que B esté dislocada al alza) y el
            # spread de precio por encima de su media.
            elif vol_z_vals[i] < -z_entry and price_z_vals[i] > 0.0:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = exit_condition[i] or bars_in_pos >= hold_max
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short