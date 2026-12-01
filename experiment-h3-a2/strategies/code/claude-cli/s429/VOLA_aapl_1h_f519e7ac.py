import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 70, "int"),
    "rank_len": (120, 900, "int"),
    "vol_pct": (0.2, 0.5, "float"),
    "ma_len": (50, 400, "int"),
    "hold_bars": (7, 50, "int"),
}


def indicators(df, vol_len, rank_len, vol_pct, ma_len, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(vol_len).std()

    rv_rank = rv.rolling(rank_len).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).sum() / (len(x) - 1)
        if len(x) > 1 else np.nan,
        raw=False,
    )

    sma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_rank"] = rv_rank
    out["sma"] = sma
    out["close_above_sma"] = (close > sma).astype(float)
    return out


def generate_signals(df, vol_len, rank_len, vol_pct, ma_len, hold_bars):
    ind = indicators(df, vol_len, rank_len, vol_pct, ma_len, hold_bars)
    close = df["close"]

    rv_rank = ind["rv_rank"]
    above_ma = close > ind["sma"]

    cheap_vol = rv_rank < vol_pct
    expensive_vol = rv_rank > 0.70

    valid = rv_rank.notna() & ind["sma"].notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_cond = cheap_vol & above_ma & valid

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            exit_now = (bars_held >= hold_bars) or bool(expensive_vol.iloc[i])
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if bool(entry_cond.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits