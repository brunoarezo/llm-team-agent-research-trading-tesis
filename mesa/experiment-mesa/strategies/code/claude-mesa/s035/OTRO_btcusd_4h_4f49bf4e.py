import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.4, 2.0, "float"),
    "vr_max": (0.5, 1.0, "float"),
    "hold_max": (6, 12, "int"),
}


def indicators(df, k_gap, vr_max, hold_max):
    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    vwap90 = pv.rolling(90, min_periods=90).sum() / (
        volume.rolling(90, min_periods=90).sum().clip(lower=1e-8)
    )

    gap = (vwap90 - close) / vwap90.clip(lower=1e-8)

    gap_std_250 = gap.shift(1).rolling(250, min_periods=250).std()
    z_gap = gap / gap_std_250.clip(lower=1e-8)

    log_ret = np.log(close / close.shift(1))

    var_short = log_ret.rolling(12, min_periods=12).var()
    var_long_full = log_ret.rolling(96, min_periods=96).var()
    var_long = var_long_full.shift(12)

    vr = var_short / var_long.clip(lower=1e-8)

    sma10 = close.rolling(10, min_periods=10).mean()

    out = pd.DataFrame(index=df.index)
    out["vwap90"] = vwap90
    out["gap"] = gap
    out["gap_std_250"] = gap_std_250
    out["z_gap"] = z_gap
    out["var_short"] = var_short
    out["var_long"] = var_long
    out["vr"] = vr
    out["sma10"] = sma10

    return out


def generate_signals(df, k_gap, vr_max, hold_max):
    close = df["close"]
    ind = indicators(df, k_gap, vr_max, hold_max)

    z_gap = ind["z_gap"]
    vr = ind["vr"]
    sma10 = ind["sma10"]

    valid = z_gap.notna() & vr.notna() & sma10.notna()

    raw_signal = valid & (z_gap >= k_gap) & (vr <= vr_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    can_reenter = True  # true si close ya volvió a superar sma10 desde la última salida

    close_vals = close.values
    sma_vals = sma10.values
    raw_vals = raw_signal.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            # actualizar condicion de reentrada tras salida previa
            if not can_reenter:
                if valid_vals[i] and close_vals[i] > sma_vals[i]:
                    can_reenter = True

            if can_reenter and raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                can_reenter = False
        else:
            bars_held += 1
            cond_recover = valid_vals[i] and (close_vals[i] > sma_vals[i])
            cond_hold = bars_held >= hold_max

            if cond_recover or cond_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits