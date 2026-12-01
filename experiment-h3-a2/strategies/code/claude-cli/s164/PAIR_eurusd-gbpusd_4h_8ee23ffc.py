import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "min_amp": (0.5, 5.0, "float"),
    "hold_max": (5, 100, "int"),
}

_ATR_PERIOD = 14


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df_a, df_b, lookback, entry_z, exit_z, min_amp, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    # Log-precio de cada pata (eurusd = A, gbpusd = B)
    r_e = np.log(a["close"])
    r_g = np.log(b["close"])

    mean_e = r_e.rolling(lookback).mean()
    std_e = r_e.rolling(lookback).std()
    mean_g = r_g.rolling(lookback).mean()
    std_g = r_g.rolling(lookback).std()

    z_e = (r_e - mean_e) / std_e
    z_g = (r_g - mean_g) / std_g

    # Residuo entre patas y su z-score propio
    s = z_e - z_g
    mean_s = s.rolling(lookback).mean()
    std_s = s.rolling(lookback).std()
    z = (s - mean_s) / std_s

    # Amplitud del residuo convertida a unidades de precio (fraccionales)
    amp = s.abs() * std_e

    # ATR(14) fraccional de cada pata y su promedio combinado
    tr_e = _true_range(a)
    tr_g = _true_range(b)
    atr_e = tr_e.rolling(_ATR_PERIOD).mean()
    atr_g = tr_g.rolling(_ATR_PERIOD).mean()
    atr_e_pct = atr_e / a["close"]
    atr_g_pct = atr_g / b["close"]
    atr_avg_pct = (atr_e_pct + atr_g_pct) / 2.0

    threshold_amp = min_amp * atr_avg_pct

    out = pd.DataFrame(index=idx)
    out["r_e"] = r_e
    out["r_g"] = r_g
    out["z_e"] = z_e
    out["z_g"] = z_g
    out["s"] = s
    out["z"] = z
    out["std_e"] = std_e
    out["amp"] = amp
    out["atr_e_pct"] = atr_e_pct
    out["atr_g_pct"] = atr_g_pct
    out["atr_avg_pct"] = atr_avg_pct
    out["threshold_amp"] = threshold_amp
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, min_amp, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, min_amp, hold_max)
    idx = ind.index

    z = ind["z"]
    amp = ind["amp"]
    threshold_amp = ind["threshold_amp"]

    valid = z.notna() & amp.notna() & threshold_amp.notna()
    amp_ok = valid & (amp > threshold_amp)

    # Spread barato -> largo spread (comprar eurusd / vender gbpusd)
    long_cond = (amp_ok & (z < -entry_z)).to_numpy()
    # Spread caro -> corto spread (vender eurusd / comprar gbpusd)
    short_cond = (amp_ok & (z > entry_z)).to_numpy()

    z_arr = z.to_numpy()
    valid_arr = valid.to_numpy()
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        if state == 0:
            if long_cond[i]:
                entries_long[i] = True
                state = 1
                entry_i = i
            elif short_cond[i]:
                entries_short[i] = True
                state = -1
                entry_i = i
        else:
            if not valid_arr[i]:
                continue
            bars_held = i - entry_i
            reverted = abs(z_arr[i]) < exit_z
            timed_out = bars_held >= hold_max
            if reverted or timed_out:
                if state == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                state = 0
                entry_i = -1

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto