import pandas as pd
import numpy as np

PARAM_SPACE = {
    "chan_len": (30, 90, "int"),
    "pen_atr": (0.1, 0.6, "float"),
    "atr_len": (10, 30, "int"),
    "target_atr": (2.0, 7.0, "float"),
    "give_atr": (0.5, 2.0, "float"),
}


def _operable_mask(df):
    idx = df.index
    if hasattr(idx, "hour"):
        hours = idx.hour
    else:
        hours = pd.DatetimeIndex(idx).hour
    return hours != 0


def indicators(df, chan_len, pen_atr, atr_len, target_atr, give_atr):
    chan_len = int(chan_len)
    atr_len = int(atr_len)

    mask = _operable_mask(df)
    sub = df.loc[mask]

    high_sub = sub["high"]
    low_sub = sub["low"]
    close_sub = sub["close"]
    prev_close_sub = close_sub.shift(1)

    tr1 = high_sub - low_sub
    tr2 = (high_sub - prev_close_sub).abs()
    tr3 = (low_sub - prev_close_sub).abs()
    tr_sub = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_sub = tr_sub.rolling(window=atr_len, min_periods=atr_len).mean()
    atr0_sub = atr_sub.shift(1)

    channel_high_sub = (
        high_sub.rolling(window=chan_len, min_periods=chan_len).max().shift(1)
    )
    threshold_sub = channel_high_sub + pen_atr * atr0_sub

    channel_high = pd.Series(np.nan, index=df.index)
    atr0 = pd.Series(np.nan, index=df.index)
    threshold = pd.Series(np.nan, index=df.index)
    operable = pd.Series(False, index=df.index)

    channel_high.loc[sub.index] = channel_high_sub
    atr0.loc[sub.index] = atr0_sub
    threshold.loc[sub.index] = threshold_sub
    operable.loc[sub.index] = True

    out = pd.DataFrame(
        {
            "channel_high": channel_high,
            "atr0": atr0,
            "threshold": threshold,
            "operable": operable.astype(float),
            # target_atr y give_atr determinan niveles dependientes de la entrada
            # (no son continuos sin estado); se usan en generate_signals para las salidas.
            "target_atr_param": float(target_atr),
            "give_atr_param": float(give_atr),
        },
        index=df.index,
    )
    return out


def generate_signals(df, chan_len, pen_atr, atr_len, target_atr, give_atr):
    ind = indicators(df, chan_len, pen_atr, atr_len, target_atr, give_atr)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    mask = _operable_mask(df)
    sub_idx = df.index[mask]

    close = df["close"]
    channel_high = ind["channel_high"]
    atr0 = ind["atr0"]

    in_position = False
    p_e = None
    h_e = None
    atr_e = None
    bars_held = 0
    max_hold = 30

    for ts in sub_idx:
        c = close.loc[ts]

        if not in_position:
            h = channel_high.loc[ts]
            a0 = atr0.loc[ts]
            if pd.notna(h) and pd.notna(a0) and c >= h + pen_atr * a0:
                entries.loc[ts] = True
                in_position = True
                p_e = c
                h_e = h
                atr_e = a0
                bars_held = 0
        else:
            bars_held += 1
            hit_target = c >= p_e + target_atr * atr_e
            hit_stop = c <= h_e - give_atr * atr_e
            hit_time = bars_held >= max_hold

            if hit_target or hit_stop or hit_time:
                exits.loc[ts] = True
                in_position = False
                p_e = None
                h_e = None
                atr_e = None
                bars_held = 0

    return entries, exits