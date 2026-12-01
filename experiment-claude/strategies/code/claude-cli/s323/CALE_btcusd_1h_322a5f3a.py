import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_look": (3, 12, "int"),
    "n_vol": (100, 400, "int"),
    "k": (0.3, 3.0, "float"),
    "tp": (0.3, 3.0, "float"),
    "hold_bars": (8, 48, "int"),
}


def indicators(df, n_look, n_vol, k, tp, hold_bars):
    close = df["close"]
    ret1 = close.pct_change()

    vol = ret1.rolling(n_vol, min_periods=n_vol).std()

    cum_ret_look = close.pct_change(n_look)

    dow = df.index.dayofweek  # lunes=0 ... domingo=6
    low_participation_day = pd.Series(
        np.isin(dow, [4, 5, 6]), index=df.index
    )

    weak_threshold = -k * vol

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["vol"] = vol
    out["cum_ret_look"] = cum_ret_look
    out["weak_threshold"] = weak_threshold
    out["low_participation_day"] = low_participation_day.astype(float)
    out["dow"] = dow.astype(float)
    return out


def generate_signals(df, n_look, n_vol, k, tp, hold_bars):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_look, n_vol, k, tp, hold_bars)
    cum_ret_look = ind["cum_ret_look"]
    vol = ind["vol"]
    weak_threshold = ind["weak_threshold"]
    low_day = ind["low_participation_day"].astype(bool)
    dow = df.index.dayofweek

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_day = low_day.to_numpy()
    cond_weak = (cum_ret_look < weak_threshold).to_numpy()
    valid = (~cum_ret_look.isna()) & (~weak_threshold.isna())
    valid = valid.to_numpy()

    close_arr = close.to_numpy()
    vol_arr = vol.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            forced_monday_close = (dow[i] == 0) and (i > entry_idx)

            cur_vol = vol_arr[entry_idx]
            tp_hit = False
            if not np.isnan(cur_vol) and cur_vol > 0 and entry_price > 0:
                cum_ret_since_entry = (close_arr[i] / entry_price) - 1.0
                if cum_ret_since_entry > tp * cur_vol:
                    tp_hit = True

            if bars_held >= hold_bars or tp_hit or forced_monday_close:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if valid[i] and cond_day[i] and cond_weak[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]

    return entries, exits