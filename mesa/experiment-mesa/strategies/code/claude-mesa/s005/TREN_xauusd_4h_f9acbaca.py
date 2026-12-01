import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "imp_atr": (2.0, 7.0, "float"),
    "trail_atr": (1.5, 5.5, "float"),
    "hold_max": (6, 32, "int"),
}


def _sub_frame(df):
    hour = pd.Series(df.index, index=df.index)
    hour = hour.map(lambda ts: ts.hour if hasattr(ts, "hour") else -1)
    mask = hour != 0
    sub = df[mask].copy()
    sub = sub.reset_index(drop=False)
    sub = sub.rename(columns={sub.columns[0]: "orig_index"})
    return sub, mask


def _compute(df):
    sub, mask = _sub_frame(df)

    high = sub["high"]
    low = sub["low"]
    close = sub["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    sub["tr"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    sub["atr"] = sub["tr"].rolling(20).mean()
    sub["sma"] = sub["close"].rolling(140).mean()

    for k in (4, 6, 9, 13):
        sub[f"imp_{k}"] = sub["close"] - sub["close"].shift(k)
        sub[f"atrprev_{k}"] = sub["atr"].shift(k)

    return sub, mask


def indicators(df, imp_atr, trail_atr, hold_max):
    sub, mask = _compute(df)

    long_cond_1 = (
        (sub["imp_4"] >= imp_atr * sub["atrprev_4"])
        | (sub["imp_6"] >= imp_atr * sub["atrprev_6"])
        | (sub["imp_9"] >= imp_atr * sub["atrprev_9"])
        | (sub["imp_13"] >= imp_atr * sub["atrprev_13"])
    )
    long_cond_2 = sub["close"] > sub["sma"]
    sub["long_signal"] = long_cond_1 & long_cond_2

    out = pd.DataFrame(index=df.index)
    out["atr"] = sub.set_index("orig_index")["atr"].reindex(df.index)
    out["sma"] = sub.set_index("orig_index")["sma"].reindex(df.index)
    for k in (4, 6, 9, 13):
        out[f"imp_{k}"] = sub.set_index("orig_index")[f"imp_{k}"].reindex(df.index)
    out["long_signal"] = sub.set_index("orig_index")["long_signal"].reindex(
        df.index, fill_value=False
    )
    return out


def generate_signals(df, imp_atr, trail_atr, hold_max):
    sub, mask = _compute(df)

    long_cond_1 = (
        (sub["imp_4"] >= imp_atr * sub["atrprev_4"])
        | (sub["imp_6"] >= imp_atr * sub["atrprev_6"])
        | (sub["imp_9"] >= imp_atr * sub["atrprev_9"])
        | (sub["imp_13"] >= imp_atr * sub["atrprev_13"])
    )
    long_cond_2 = sub["close"] > sub["sma"]
    sub["long_signal"] = long_cond_1 & long_cond_2

    n = len(sub)
    entries_sub = pd.Series(False, index=sub.index)
    exits_sub = pd.Series(False, index=sub.index)

    in_position = False
    e = -1
    A = 0.0
    P = 0.0

    for i in range(n):
        if not in_position:
            if bool(sub["long_signal"].iloc[i]):
                atr_val = sub["atr"].iloc[i]
                if pd.notna(atr_val):
                    entries_sub.iat[i] = True
                    in_position = True
                    e = i
                    A = float(atr_val)
                    P = float(sub["close"].iloc[i])
                    running_max = P
        else:
            if i > e:
                close_i = float(sub["close"].iloc[i])
                if close_i > running_max:
                    running_max = close_i
                M_i = running_max

                cond_trail = close_i <= (M_i - trail_atr * A)
                cond_stop = close_i <= (P - 1.5 * A)
                cond_hold = (i - e) >= hold_max

                if cond_trail or cond_stop or cond_hold:
                    exits_sub.iat[i] = True
                    in_position = False
                    e = -1

    sub["entry_flag"] = entries_sub
    sub["exit_flag"] = exits_sub

    entries = (
        sub.set_index("orig_index")["entry_flag"]
        .reindex(df.index, fill_value=False)
    )
    exits = (
        sub.set_index("orig_index")["exit_flag"]
        .reindex(df.index, fill_value=False)
    )

    return entries, exits