import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_noche": (3, 12, "int"),
    "umbral_noche": (0.5, 3.0, "float"),
    "vol_ratio": (0.3, 1.2, "float"),
    "hold_bars": (2, 16, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

HORA_ENTRADA_UTC = 0
N_VOL_DAYS = 20
ATR_WINDOW = 14


def indicators(df, n_noche, umbral_noche, vol_ratio, hold_bars, stop_atr):
    n_noche = int(n_noche)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    close_prev1 = close.shift(1)
    close_prev_ventana = close.shift(n_noche + 1)
    volume_prev1 = volume.shift(1)

    night_ret = (close_prev1 - close_prev_ventana) / close_prev_ventana
    night_vol = volume_prev1.rolling(n_noche, min_periods=n_noche).sum()
    night_low = low.shift(1).rolling(n_noche, min_periods=n_noche).min()
    prev_close_before_night = close_prev_ventana

    hour_utc = pd.Series(df.index.hour, index=df.index)
    is_entry_hour = hour_utc == HORA_ENTRADA_UTC

    night_ret_entry_only = night_ret.where(is_entry_hour).dropna()
    vol_std_sub = night_ret_entry_only.rolling(N_VOL_DAYS, min_periods=N_VOL_DAYS).std()

    night_vol_entry_only = night_vol.where(is_entry_hour).dropna()
    avg_vol_sub = night_vol_entry_only.rolling(N_VOL_DAYS, min_periods=N_VOL_DAYS).mean()

    vol_std = pd.Series(np.nan, index=df.index)
    vol_std.loc[vol_std_sub.index] = vol_std_sub.values
    vol_std = vol_std.ffill()

    avg_night_vol = pd.Series(np.nan, index=df.index)
    avg_night_vol.loc[avg_vol_sub.index] = avg_vol_sub.values
    avg_night_vol = avg_night_vol.ffill()

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()

    stop_level = night_low - stop_atr * atr
    ret_threshold = -umbral_noche * vol_std
    vol_threshold = vol_ratio * avg_night_vol

    out = pd.DataFrame(index=df.index)
    out["night_ret"] = night_ret
    out["vol_std"] = vol_std
    out["ret_threshold"] = ret_threshold
    out["night_vol"] = night_vol
    out["avg_night_vol"] = avg_night_vol
    out["vol_threshold"] = vol_threshold
    out["atr"] = atr
    out["night_low"] = night_low
    out["prev_close_before_night"] = prev_close_before_night
    out["stop_level"] = stop_level
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, n_noche, umbral_noche, vol_ratio, hold_bars, stop_atr):
    n_noche = int(n_noche)
    hold_bars = int(hold_bars)

    ind = indicators(df, n_noche, umbral_noche, vol_ratio, hold_bars, stop_atr)

    close = df["close"].values
    hour_utc = df.index.hour
    is_entry_hour = hour_utc == HORA_ENTRADA_UTC

    night_ret = ind["night_ret"].values
    vol_std = ind["vol_std"].values
    night_vol = ind["night_vol"].values
    avg_night_vol = ind["avg_night_vol"].values
    night_low = ind["night_low"].values
    atr = ind["atr"].values
    prev_close_before_night = ind["prev_close_before_night"].values

    valid = (
        ~np.isnan(night_ret)
        & ~np.isnan(vol_std)
        & (vol_std > 0)
        & ~np.isnan(night_vol)
        & ~np.isnan(avg_night_vol)
        & (avg_night_vol > 0)
        & ~np.isnan(night_low)
        & ~np.isnan(atr)
        & ~np.isnan(prev_close_before_night)
    )

    raw_entry = (
        is_entry_hour
        & valid
        & (night_ret < -umbral_noche * vol_std)
        & (night_vol < vol_ratio * avg_night_vol)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    stop_level = -np.inf
    target_level = np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close[i]
            exit_now = False
            if price >= target_level:
                exit_now = True
            elif price < stop_level:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            if exit_now:
                exits[i] = True
                in_position = False

        if not in_position and raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            stop_level = night_low[i] - stop_atr * atr[i]
            target_level = prev_close_before_night[i]

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )