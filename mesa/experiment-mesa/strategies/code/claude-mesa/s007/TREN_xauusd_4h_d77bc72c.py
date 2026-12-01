import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_mom": (3, 15, "int"),
    "pmom_lo": (0.45, 0.80, "float"),
    "pvol_hi": (0.15, 0.50, "float"),
    "tp_r": (1.5, 4.0, "float"),
}

_ATR_N = 14
_PCTL_WINDOW = 500
_VOL_LO = 0.05
_MOM_HI = 0.93
_HOLD_MAX = 30
_STOP_MULT = 1.8


def _rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    def _pct(arr):
        x = arr[-1]
        if np.isnan(x):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return np.nan
        return (valid <= x).sum() / len(valid)

    return series.rolling(window=window, min_periods=1).apply(_pct, raw=True)


def indicators(df, n_mom, pmom_lo, pvol_hi, tp_r):
    close = df["close"]
    volume = df["volume"]

    r_n = close / close.shift(n_mom) - 1.0
    v_n = volume.rolling(window=n_mom, min_periods=n_mom).sum()

    r_pct = _rolling_percentile(r_n, _PCTL_WINDOW)
    v_pct = _rolling_percentile(v_n, _PCTL_WINDOW)

    prev_close = close.shift(n_mom)
    close_above = (close > prev_close).astype(float)

    high = df["high"]
    low = df["low"]
    prev_close1 = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close1).abs(),
            (low - prev_close1).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=_ATR_N, min_periods=_ATR_N).mean()

    out = pd.DataFrame(index=df.index)
    out["r_n"] = r_n
    out["v_n"] = v_n
    out["r_pct"] = r_pct
    out["v_pct"] = v_pct
    out["close_above"] = close_above
    out["atr"] = atr
    return out


def generate_signals(df, n_mom, pmom_lo, pvol_hi, tp_r):
    ind = indicators(df, n_mom, pmom_lo, pvol_hi, tp_r)
    n = len(df)

    r_pct = ind["r_pct"].to_numpy()
    v_pct = ind["v_pct"].to_numpy()
    close_above = ind["close_above"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    hours = df.index.hour

    raw_signal = (
        (r_pct >= pmom_lo)
        & (r_pct <= _MOM_HI)
        & (v_pct >= _VOL_LO)
        & (v_pct <= pvol_hi)
        & (close_above > 0.5)
        & ~np.isnan(atr)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan
    target_price = np.nan
    hold_count = 0

    for t in range(n - 1):
        if not in_position:
            if raw_signal[t]:
                entry_bar = t + 1
                if hours[entry_bar] == 0:
                    continue
                entry_price = df["open"].to_numpy()[entry_bar]
                risk = _STOP_MULT * atr[t]
                stop_price = entry_price - risk
                target_price = entry_price + tp_r * risk
                entries[entry_bar] = True
                in_position = True
                entry_idx = entry_bar
                hold_count = 0
        else:
            if t <= entry_idx:
                continue
            hold_count = t - entry_idx
            hit_stop = low[t] <= stop_price
            hit_target = high[t] >= target_price
            expired = hold_count >= _HOLD_MAX

            if hit_stop or hit_target or expired:
                exit_bar = t
                if hours[exit_bar] == 0:
                    if exit_bar + 1 < n:
                        exit_bar = exit_bar + 1
                    else:
                        exit_bar = t
                exits[exit_bar] = True
                in_position = False
                entry_idx = -1

    if in_position and entry_idx != -1:
        last = n - 1
        if hours[last] == 0 and last - 1 > entry_idx:
            exits[last - 1] = True
        else:
            exits[last] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s