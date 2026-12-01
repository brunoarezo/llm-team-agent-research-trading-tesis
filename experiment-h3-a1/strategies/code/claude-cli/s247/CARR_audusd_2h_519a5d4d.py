import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "pct": (0.10, 0.60, "float"),
    "vol_mult": (0.5, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ema_n, atr_n, pct, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ema = close.ewm(span=ema_n, adjust=False, min_periods=ema_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=atr_n, adjust=False, min_periods=atr_n).mean()

    # Percentil rolling del ATR actual respecto a su ventana de ema_n valores pasados (sin mirar al futuro).
    atr_pct_rank = atr.rolling(window=ema_n, min_periods=ema_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    atr_median = atr.rolling(window=ema_n, min_periods=ema_n).median()

    vol_avg = volume.rolling(window=atr_n, min_periods=atr_n).mean()

    trend_up = close > ema
    contraction = atr_pct_rank <= pct
    calm_volume = volume < (vol_avg * vol_mult)
    calm_ended = atr > atr_median

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["atr_median"] = atr_median
    out["vol_avg"] = vol_avg
    out["trend_up"] = trend_up.astype(float)
    out["contraction"] = contraction.astype(float)
    out["calm_volume"] = calm_volume.astype(float)
    out["calm_ended"] = calm_ended.astype(float)
    return out


def generate_signals(df, ema_n, atr_n, pct, vol_mult, hold_max):
    ind = indicators(df, ema_n, atr_n, pct, vol_mult, hold_max)

    trend_up = ind["trend_up"] > 0.5
    contraction = ind["contraction"] > 0.5
    calm_volume = ind["calm_volume"] > 0.5
    calm_ended = ind["calm_ended"] > 0.5

    valid = ind["ema"].notna() & ind["atr_pct_rank"].notna() & ind["atr_median"].notna() & ind["vol_avg"].notna()

    entries = trend_up & contraction & calm_volume & valid

    close = df["close"]
    ema = ind["ema"]
    trend_break = close < ema

    exit_signal = (calm_ended | trend_break) & valid

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_held = 0

    entries_out = pd.Series(final_entries, index=df.index)
    exits_out = pd.Series(final_exits, index=df.index)

    return entries_out, exits_out