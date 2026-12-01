import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "thr_mom": (0.2, 1.6, "float"),
    "part_q": (0.4, 0.9, "float"),
    "hold_max": (6, 42, "int"),
}


def indicators(df, thr_mom, part_q, hold_max):
    close = df["close"]
    volume = df["volume"]

    mom = close / close.shift(30) - 1.0

    log_ret = np.log(close / close.shift(1))
    sigma1 = log_ret.rolling(60).std()

    z_mom = mom / (sigma1 * math.sqrt(30))
    z_mom = z_mom.where(sigma1 > 0)

    burst_mean = volume.rolling(6).mean()
    base_mean = volume.shift(6).rolling(90).mean()

    part = burst_mean / base_mean
    part = part.where(base_mean > 0)

    q_ref = part.shift(1).rolling(500).quantile(part_q)

    sma20 = close.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["sigma1"] = sigma1
    out["z_mom"] = z_mom
    out["part"] = part
    out["q_ref"] = q_ref
    out["sma20"] = sma20
    return out


def generate_signals(df, thr_mom, part_q, hold_max):
    ind = indicators(df, thr_mom, part_q, hold_max)
    close = df["close"]

    z_mom = ind["z_mom"]
    part = ind["part"]
    q_ref = ind["q_ref"]
    sma20 = ind["sma20"]

    raw_long = (
        (z_mom >= thr_mom)
        & (part >= 1.0)
        & (part >= q_ref)
        & z_mom.notna()
        & part.notna()
        & q_ref.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_sma = close.iloc[i] < sma20.iloc[i] if pd.notna(sma20.iloc[i]) else False
            exit_hold = bars_held >= hold_max
            if exit_sma or exit_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if bool(raw_long.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits