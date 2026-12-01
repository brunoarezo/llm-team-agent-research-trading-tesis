import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_len": (240, 720, "int"),
    "trail_atr": (3.0, 8.0, "float"),
    "atr_len": (48, 192, "int"),
}

def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()
    return atr


def indicators(df, mom_len, trail_atr, atr_len):
    close = df["close"]

    mom = close / close.shift(mom_len) - 1.0
    atr = _atr(df, atr_len)

    mom_positive = (mom > 0).astype(float)
    mom_nonpositive = (mom <= 0).astype(float)

    # Fraccion de las 240 barras previas (s = t-1 .. t-240) con mom <= 0
    frac_prev_nonpositive = mom_nonpositive.shift(1).rolling(
        window=240, min_periods=240
    ).mean()

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["atr"] = atr
    out["mom_positive"] = mom_positive
    out["frac_prev_nonpositive"] = frac_prev_nonpositive
    return out


def generate_signals(df, mom_len, trail_atr, atr_len):
    close = df["close"]

    ind = indicators(df, mom_len, trail_atr, atr_len)
    mom = ind["mom"]
    atr = ind["atr"]
    frac_prev_nonpositive = ind["frac_prev_nonpositive"]

    entry_condition = (mom > 0) & (frac_prev_nonpositive >= 0.95)
    entry_condition = entry_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close = np.nan

    entry_vals = entry_condition.values
    close_vals = close.values
    atr_vals = atr.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                max_close = close_vals[i]
        else:
            if close_vals[i] > max_close:
                max_close = close_vals[i]
            a = atr_vals[i]
            if not np.isnan(a) and close_vals[i] <= max_close - trail_atr * a:
                exits.iloc[i] = True
                in_position = False
                max_close = np.nan

    return entries, exits