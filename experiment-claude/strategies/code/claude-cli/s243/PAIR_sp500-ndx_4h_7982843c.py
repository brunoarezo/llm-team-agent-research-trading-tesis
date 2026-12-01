import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (15, 80, "int"),
    "z_entry": (1.2, 3.5, "float"),
    "atr_mult": (0.8, 2.5, "float"),
    "exit_frac": (0.3, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, atr_mult, exit_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    d = r_a - r_b
    sd = d.shift(1).rolling(lookback).std()
    mean_d = d.shift(1).rolling(lookback).mean()

    z = (d - mean_d) / sd

    prev_close_a = close_a.shift(1)
    tr_a = pd.concat(
        [
            df_a["high"] - df_a["low"],
            (df_a["high"] - prev_close_a).abs(),
            (df_a["low"] - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_a = tr_a.shift(1).rolling(lookback).mean()

    calm = tr_a < (atr_mult * atr_a)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["sd"] = sd
    out["z"] = z
    out["tr_a"] = tr_a
    out["atr_a"] = atr_a
    out["calm"] = calm

    return out


def generate_signals(df_a, df_b, lookback, z_entry, atr_mult, exit_frac, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, atr_mult, exit_frac, hold_max)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z = ind["z"]
    d = ind["d"]
    calm = ind["calm"]

    valid = z.notna() & d.notna() & calm.notna()

    raw_long_entry = valid & calm & (d < -z_entry * ind["sd"])
    raw_short_entry = valid & calm & (d > z_entry * ind["sd"])

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0
    entry_div = 0.0  # magnitud de la divergencia original (d en la barra de entrada)
    cum_ret = 0.0  # retorno acumulado del spread desde la entrada

    d_vals = d.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    for i in range(n):
        di = d_vals[i]

        if position == 0:
            if not np.isnan(di) and raw_long_vals[i]:
                position = 1
                bars_in_pos = 0
                entry_div = abs(di)
                cum_ret = 0.0
                entries_long.iloc[i] = True
            elif not np.isnan(di) and raw_short_vals[i]:
                position = -1
                bars_in_pos = 0
                entry_div = abs(di)
                cum_ret = 0.0
                entries_short.iloc[i] = True
        else:
            if np.isnan(di):
                continue

            bars_in_pos += 1
            # retorno de la barra actual para el spread mantenido
            bar_ret = di if position == 1 else -di
            cum_ret += bar_ret

            recovered = cum_ret >= (exit_frac * entry_div) if entry_div > 0 else False
            timed_out = bars_in_pos >= hold_max

            if recovered or timed_out:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
                entry_div = 0.0
                cum_ret = 0.0

    return entries_long, exits_long, entries_short, exits_short