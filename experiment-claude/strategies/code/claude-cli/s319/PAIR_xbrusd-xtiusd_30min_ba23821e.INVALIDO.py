import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "q_vol": (1.2, 5.0, "float"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, q_vol, z_in, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    log_ratio = np.log(close_a / close_b)
    ratio_mean = log_ratio.rolling(ventana, min_periods=ventana).mean()
    ratio_std = log_ratio.rolling(ventana, min_periods=ventana).std()
    zscore = (log_ratio - ratio_mean) / ratio_std.replace(0.0, np.nan)

    vol_mean_a = vol_a.rolling(ventana, min_periods=ventana).mean()
    vol_mean_b = vol_b.rolling(ventana, min_periods=ventana).mean()
    vol_ratio_a = vol_a / vol_mean_a.replace(0.0, np.nan)
    vol_ratio_b = vol_b / vol_mean_b.replace(0.0, np.nan)

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "ratio_mean": ratio_mean,
            "ratio_std": ratio_std,
            "zscore": zscore,
            "vol_mean_a": vol_mean_a,
            "vol_mean_b": vol_mean_b,
            "vol_ratio_a": vol_ratio_a,
            "vol_ratio_b": vol_ratio_b,
            "ret_a": ret_a,
            "ret_b": ret_b,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, q_vol, z_in, hold_max):
    ind = indicators(df_a, df_b, ventana, q_vol, z_in, hold_max)

    z = ind["zscore"]
    vol_spike_a = ind["vol_ratio_a"] > q_vol
    vol_spike_b = ind["vol_ratio_b"] > q_vol
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]

    # Spread barato: dislocación mecánica en la pata A (venta aislada de gran
    # tamaño) empuja z hacia abajo -> comprar el spread (largo A, corto B).
    raw_long_entry = (
        vol_spike_a
        & (~vol_spike_b)
        & (ret_a < 0)
        & (z < -z_in)
    ).fillna(False)

    # Espejo simétrico: dislocación mecánica en la pata B empuja z hacia
    # arriba -> vender el spread (corto A, largo B).
    raw_short_entry = (
        vol_spike_b
        & (~vol_spike_a)
        & (ret_b < 0)
        & (z > z_in)
    ).fillna(False)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    rle = raw_long_entry.values
    rse = raw_short_entry.values
    valid = ~np.isnan(z_vals)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        if position == 0:
            if rle[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif rse[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if z_vals[i] >= 0.0 or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if z_vals[i] <= 0.0 or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short