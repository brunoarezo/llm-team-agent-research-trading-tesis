import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "k_shock": (1.3, 3.0, "float"),
    "n_ma": (10, 60, "int"),
    "hold_bars": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, k_shock, n_ma, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()

    is_shock = (tr > k_shock * atr) & (df["close"] < df["open"])
    shock_close = df["close"].where(is_shock)
    shock_low = df["low"].where(is_shock)

    # última barra de choque conocida hasta la barra actual (sin mirar futuro)
    last_shock_close = shock_close.ffill()
    last_shock_low = shock_low.ffill()
    is_shock_2back = is_shock.shift(2).fillna(False)

    ma = df["close"].rolling(n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["is_shock"] = is_shock
    out["is_shock_2back"] = is_shock_2back
    out["shock_close_ref"] = shock_close.shift(2).ffill()
    out["shock_low_ref"] = shock_low.shift(2).ffill()
    out["ma"] = ma
    out["no_continuation"] = tr < atr
    return out


def generate_signals(df, atr_n, k_shock, n_ma, hold_bars):
    ind = indicators(df, atr_n, k_shock, n_ma, hold_bars)

    shock_close_ref = ind["shock_close_ref"]
    shock_low_ref = ind["shock_low_ref"]

    cond_shock_2back = ind["is_shock_2back"]
    cond_no_continuation = ind["no_continuation"] & (df["close"] >= shock_close_ref)
    cond_below_ma = df["close"] < ind["ma"]

    entries_raw = (
        cond_shock_2back
        & cond_no_continuation
        & cond_below_ma
        & shock_close_ref.notna()
        & ind["ma"].notna()
        & ind["atr"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    ref_low = np.nan

    entries_arr = entries_raw.to_numpy()
    close_arr = df["close"].to_numpy()
    ma_arr = ind["ma"].to_numpy()
    shock_low_arr = shock_low_ref.to_numpy()

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                ref_low = shock_low_arr[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            close_i = close_arr[i]
            ma_i = ma_arr[i]

            hit_ma = (not np.isnan(ma_i)) and (close_i > ma_i)
            hit_time = bars_held >= hold_bars
            hit_stop = (not np.isnan(ref_low)) and (close_i < ref_low)

            if hit_ma or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                ref_low = np.nan

    return entries, exits