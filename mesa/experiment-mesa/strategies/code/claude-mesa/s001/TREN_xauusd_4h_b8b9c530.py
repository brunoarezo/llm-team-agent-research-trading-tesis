import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_len": (15, 100, "int"),
    "mom_thr": (-0.5, 1.0, "float"),
    "atr_trail": (1.0, 4.0, "float"),
}

MOM_LOOKBACK = 60
Z_WINDOW = 250
ATR_LEN = 20


def _atr(df, length):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def indicators(df, ema_len, mom_thr, atr_trail):
    close = df["close"]

    ema = close.ewm(span=ema_len, adjust=False, min_periods=ema_len).mean()

    ret60 = close / close.shift(MOM_LOOKBACK) - 1.0
    ret60_std = ret60.rolling(Z_WINDOW, min_periods=Z_WINDOW).std()
    z = ret60 / ret60_std.replace(0.0, np.nan)

    atr20 = _atr(df, ATR_LEN)

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["ret60"] = ret60
    out["z_momentum"] = z
    out["atr20"] = atr20
    out["above_ema"] = (close > ema).astype(float)
    out["mom_thr"] = mom_thr
    out["atr_trail"] = atr_trail
    return out


def generate_signals(df, ema_len, mom_thr, atr_trail):
    close = df["close"]
    ind = indicators(df, ema_len, mom_thr, atr_trail)

    above_ema = close > ind["ema"]
    mom_ok = ind["z_momentum"] > mom_thr
    entry_cond = (above_ema & mom_ok).fillna(False)

    atr20 = ind["atr20"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    entry_cond_vals = entry_cond.values
    atr_vals = atr20.values

    in_position = False
    running_max_close = -np.inf

    for t in range(n - 1):
        if not in_position:
            if entry_cond_vals[t]:
                entries[t + 1] = True
                in_position = True
                running_max_close = close_vals[t]
        else:
            running_max_close = max(running_max_close, close_vals[t])
            atr_t = atr_vals[t]
            if not np.isnan(atr_t):
                trail_level = running_max_close - atr_trail * atr_t
                if close_vals[t] <= trail_level:
                    exits[t + 1] = True
                    in_position = False
                    running_max_close = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s