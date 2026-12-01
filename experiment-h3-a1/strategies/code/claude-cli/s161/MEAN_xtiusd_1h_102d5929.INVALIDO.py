import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_in": (0.5, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "k_out": (0.2, 1.0, "float"),
    "hold_max": (4, 24, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

# Ventana de rollover/mantenimiento del CFD de crudo (hora UTC), estructural,
# no se optimiza: 21:00-22:00 UTC es el tramo de menor volumen de tics del día.
ILL_START = 21
ILL_END = 22
ATR_N = 14  # periodo estándar de ATR, no se optimiza


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _daily_window_stats(df, vol_n):
    hour = df.index.hour
    date = df.index.normalize()

    pre_hour = (ILL_START - 1) % 24
    pre_mask = hour == pre_hour
    end_mask = hour == ILL_END
    window_mask = (hour >= ILL_START) & (hour <= ILL_END)

    pre_close = df["close"].where(pre_mask).groupby(date).last()
    end_close = df["close"].where(end_mask).groupby(date).last()
    window_vol = df["volume"].where(window_mask).groupby(date).sum(min_count=1)
    window_low = df["low"].where(window_mask).groupby(date).min()

    daily = pd.DataFrame(
        {
            "pre_close": pre_close,
            "end_close": end_close,
            "window_vol": window_vol,
            "window_low": window_low,
        }
    ).sort_index()

    daily["d"] = np.log(daily["end_close"]) - np.log(daily["pre_close"])

    min_p = max(5, vol_n // 2)
    d_std = daily["d"].rolling(vol_n, min_periods=min_p).std().shift(1)
    daily["d_std"] = d_std.replace(0.0, np.nan)
    daily["vol_median"] = daily["window_vol"].rolling(vol_n, min_periods=min_p).median().shift(1)
    daily["z_d"] = daily["d"] / daily["d_std"]

    return daily


def _causal_daily_map(df, daily, columns):
    """Mapea valores diarios a cada barra, visibles solo desde la barra en que
    se cierra la ventana ilíquida (hour == ILL_END) en adelante, y se
    arrastran hacia adelante (ffill) para no usar información futura."""
    date = df.index.normalize()
    hour = df.index.hour
    mapped = pd.DataFrame(index=df.index)
    for col in columns:
        mapped[col] = date.map(daily[col])
    known = hour >= ILL_END
    mapped = mapped.where(known)
    mapped = mapped.ffill()
    return mapped


def indicators(df, z_in, vol_n, k_out, hold_max, stop_atr):
    daily = _daily_window_stats(df, vol_n)
    raw = _causal_daily_map(
        df, daily, ["d", "z_d", "window_vol", "vol_median", "window_low", "end_close"]
    )

    atr = _atr(df, ATR_N)

    target_price = raw["end_close"] * np.exp(k_out * (-raw["d"]))
    stop_price = raw["window_low"] - stop_atr * atr

    hour = pd.Series(df.index.hour, index=df.index)
    post_hour = (ILL_END + 1) % 24

    out = pd.DataFrame(index=df.index)
    out["d"] = raw["d"]
    out["z_d"] = raw["z_d"]
    out["window_vol"] = raw["window_vol"]
    out["vol_median"] = raw["vol_median"]
    out["window_low"] = raw["window_low"]
    out["atr"] = atr
    out["target_price"] = target_price
    out["stop_price"] = stop_price
    out["hour"] = hour
    out["is_post_bar"] = (hour == post_hour).astype(float)
    return out


def generate_signals(df, z_in, vol_n, k_out, hold_max, stop_atr):
    ind = indicators(df, z_in, vol_n, k_out, hold_max, stop_atr)

    post_hour = (ILL_END + 1) % 24
    post_mask = ind["hour"] == post_hour

    cond_a = ind["z_d"] < -z_in
    cond_b = ind["window_vol"] < ind["vol_median"]
    cond_c = df["close"] > df["open"]

    entries_raw = (post_mask & cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    target_arr = ind["target_price"].to_numpy()
    stop_arr = ind["stop_price"].to_numpy()
    entries_arr = entries_raw.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_pos = False
    target = np.nan
    stop = np.nan
    entry_i = -1

    for i in range(n):
        if in_pos:
            bars_held = i - entry_i
            hit_target = (not np.isnan(target)) and close[i] >= target
            hit_stop = (not np.isnan(stop)) and low[i] <= stop
            hit_hold = bars_held >= hold_max
            if hit_target or hit_stop or hit_hold:
                exits_out[i] = True
                in_pos = False
                target = np.nan
                stop = np.nan
                entry_i = -1

        if (not in_pos) and entries_arr[i]:
            t = target_arr[i]
            s = stop_arr[i]
            if not (np.isnan(t) or np.isnan(s)):
                entries_out[i] = True
                in_pos = True
                target = t
                stop = s
                entry_i = i

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits