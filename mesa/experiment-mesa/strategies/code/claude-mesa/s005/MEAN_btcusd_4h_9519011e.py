import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_mult": (2.0, 6.0, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "target_atr": (2.0, 4.0, "float"),
    "hold_max": (4, 30, "int"),
}


def _useful_mask(df):
    return df.index.hour != 0


def _atr(df_u, period=20):
    prev_close = df_u["close"].shift(1)
    tr1 = df_u["high"] - df_u["low"]
    tr2 = (df_u["high"] - prev_close).abs()
    tr3 = (df_u["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def indicators(df, drop_mult, vol_mult, target_atr, hold_max):
    mask = _useful_mask(df)
    df_u = df.loc[mask]

    atr = _atr(df_u, 20)
    close_u = df_u["close"]
    vol_u = df_u["volume"]

    ks = [3, 6, 12, 18]
    drop_cols = {}
    for k in ks:
        atr_prev_k = atr.shift(k)
        delta = close_u - close_u.shift(k)
        drop_cols[f"delta_{k}"] = delta
        drop_cols[f"atr_prev_{k}"] = atr_prev_k
        drop_cols[f"drop_ratio_{k}"] = -delta / atr_prev_k

    min20 = close_u.rolling(20, min_periods=20).min()
    vol_med60 = vol_u.rolling(60, min_periods=60).median()

    out_u = pd.DataFrame(index=df_u.index)
    out_u["atr"] = atr
    for k in ks:
        out_u[f"drop_ratio_{k}"] = drop_cols[f"drop_ratio_{k}"]
    out_u["min20_close"] = min20
    out_u["vol_med60"] = vol_u.rolling(60, min_periods=60).median()
    out_u["is_new_min20"] = (close_u <= min20).astype(float)
    out_u["vol_ratio"] = vol_u / vol_med60

    out = pd.DataFrame(index=df.index, columns=out_u.columns, dtype=float)
    out.loc[mask] = out_u
    out = out.reindex(df.index)
    return out


def generate_signals(df, drop_mult, vol_mult, target_atr, hold_max):
    mask = _useful_mask(df)
    idx = df.index

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    df_u = df.loc[mask]
    useful_idx = df_u.index
    n = len(useful_idx)

    close_u = df_u["close"].reset_index(drop=True)
    vol_u = df_u["volume"].reset_index(drop=True)

    atr = _atr(df_u, 20).reset_index(drop=True)
    min20 = close_u.rolling(20, min_periods=20).min()
    vol_med60 = vol_u.rolling(60, min_periods=60).median()

    ks = [3, 6, 12, 18]

    entry_cond = pd.Series(False, index=range(n))

    drop_trigger = pd.Series(False, index=range(n))
    for k in ks:
        atr_prev_k = atr.shift(k)
        delta = close_u - close_u.shift(k)
        cond_k = delta <= (-drop_mult * atr_prev_k)
        cond_k = cond_k.fillna(False)
        drop_trigger = drop_trigger | cond_k

    cond_min20 = (close_u <= min20).fillna(False)
    cond_vol = (vol_u >= vol_mult * vol_med60).fillna(False)

    entry_cond = drop_trigger & cond_min20 & cond_vol

    entries_u = pd.Series(False, index=range(n))
    exits_u = pd.Series(False, index=range(n))

    in_position = False
    entry_price = None
    A = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_u.iloc[i]
            target_price = entry_price + target_atr * A
            stop_price = entry_price - 2.0 * A
            exit_now = False
            if c >= target_price:
                exit_now = True
            elif c <= stop_price:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits_u.iloc[i] = True
                in_position = False
                entry_price = None
                A = None
                bars_held = 0
            continue

        if entry_cond.iloc[i] and not pd.isna(atr.iloc[i - 1] if i - 1 >= 0 else np.nan):
            if i - 1 >= 0 and not pd.isna(atr.iloc[i - 1]):
                entries_u.iloc[i] = True
                in_position = True
                entry_price = close_u.iloc[i]
                A = atr.iloc[i - 1]
                bars_held = 0

    entries_u.index = useful_idx
    exits_u.index = useful_idx

    entries.loc[useful_idx] = entries_u
    exits.loc[useful_idx] = exits_u

    entries = entries.reindex(idx).fillna(False)
    exits = exits.reindex(idx).fillna(False)

    return entries, exits