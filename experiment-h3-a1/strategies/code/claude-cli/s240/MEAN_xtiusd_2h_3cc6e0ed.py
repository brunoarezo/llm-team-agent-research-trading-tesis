import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 25, "int"),
    "exp_mult": (1.2, 2.8, "float"),
    "act_n": (10, 40, "int"),
    "vol_ratio": (0.4, 1.0, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, atr_n, exp_mult, act_n, vol_ratio, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rango = high - low
    vol_media = volume.rolling(act_n, min_periods=act_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango"] = rango
    out["vol_media"] = vol_media
    out["rango_prev"] = rango.shift(1)
    out["atr_prev2"] = atr.shift(2)
    out["close_prev"] = close.shift(1)
    out["open_prev"] = open_.shift(1)
    out["low_prev"] = low.shift(1)
    out["vol_media_prev"] = vol_media.shift(1)

    out["es_expansion_bajista_prev"] = (
        out["rango_prev"] > exp_mult * out["atr_prev2"]
    ) & (out["close_prev"] < out["open_prev"])
    out["colapso_actividad"] = volume < vol_ratio * out["vol_media_prev"]
    out["no_siguio_cayendo"] = close >= out["close_prev"]
    out["objetivo_recuperacion"] = out["close_prev"] + 0.5 * out["rango_prev"]

    return out


def generate_signals(df, atr_n, exp_mult, act_n, vol_ratio, hold_max):
    ind = indicators(df, atr_n, exp_mult, act_n, vol_ratio, hold_max)
    close = df["close"]

    entry_cond = (
        ind["es_expansion_bajista_prev"]
        & ind["colapso_actividad"]
        & ind["no_siguio_cayendo"]
        & ind["rango_prev"].notna()
        & ind["atr_prev2"].notna()
        & ind["vol_media_prev"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    objetivo = np.nan
    invalidacion = np.nan

    entry_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    obj_arr = ind["objetivo_recuperacion"].to_numpy()
    low_prev_arr = ind["low_prev"].to_numpy()

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                in_position = True
                entry_idx = i
                objetivo = obj_arr[i]
                invalidacion = low_prev_arr[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            hit_target = close_arr[i] >= objetivo if not np.isnan(objetivo) else False
            hit_invalid = close_arr[i] < invalidacion if not np.isnan(invalidacion) else False
            hit_time = bars_held >= hold_max

            if hit_target or hit_invalid or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                objetivo = np.nan
                invalidacion = np.nan

    return entries, exits