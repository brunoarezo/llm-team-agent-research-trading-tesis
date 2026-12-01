import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_pct": (0.2, 0.8, "float"),
    "k_atr": (0.5, 3.0, "float"),
    "ema_len": (24, 192, "int"),
}

RV_WINDOW = 120
PCTL_WINDOW = 2000
ATR_WINDOW = 100
STOP_MULT = 3.0


def _atr(df, window):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def indicators(df, vol_pct, k_atr, ema_len):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(RV_WINDOW, min_periods=RV_WINDOW).std()

    # percentil del valor actual de rv respecto a los 2000 valores previos (no incluye el actual)
    rv_prev = rv.shift(1)
    rolling_quantile = rv_prev.rolling(PCTL_WINDOW, min_periods=PCTL_WINDOW).quantile(vol_pct)

    ema = close.ewm(span=ema_len, adjust=False).mean()
    atr100 = _atr(df, ATR_WINDOW)

    regime_active = rv >= rolling_quantile
    lower_band = ema - k_atr * atr100

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_threshold"] = rolling_quantile
    out["regime_active"] = regime_active.astype(float)
    out["ema"] = ema
    out["atr100"] = atr100
    out["lower_band"] = lower_band
    out["dist_to_band"] = close - lower_band
    return out


def generate_signals(df, vol_pct, k_atr, ema_len):
    ind = indicators(df, vol_pct, k_atr, ema_len)
    close = df["close"]

    regime_active = ind["regime_active"] > 0.5
    touch = close <= ind["lower_band"]

    raw_entry = regime_active & touch
    entry_signal = raw_entry.shift(1).fillna(False)

    ema = ind["ema"]
    atr100 = ind["atr100"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan

    close_vals = close.values
    ema_vals = ema.values
    atr_vals = atr100.values
    entry_sig_vals = entry_signal.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
        else:
            price = close_vals[i]
            take_profit = (not np.isnan(ema_vals[i])) and (price >= ema_vals[i])
            stop = (not np.isnan(atr_vals[i])) and (price <= entry_price - STOP_MULT * atr_vals[i])
            if take_profit or stop:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits