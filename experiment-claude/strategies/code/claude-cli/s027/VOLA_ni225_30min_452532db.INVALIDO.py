import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exp_mult": (1.0, 3.0, "float"),
    "vol_mult": (0.4, 1.6, "float"),
    "atr_period": (16, 80, "int"),
    "hold_bars": (2, 20, "int"),
    "low_liq_hours": (3, 10, "int"),
}


def indicators(df, exp_mult, vol_mult, atr_period, hold_bars, low_liq_hours):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # ATR clásico (True Range) sobre atr_period barras, solo con datos pasados.
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()

    bar_range = high - low
    range_expansion = bar_range / atr.replace(0, np.nan)

    vol_ma = volume.rolling(window=atr_period, min_periods=atr_period).mean()
    vol_ratio = volume / vol_ma.replace(0, np.nan)

    safe_range = bar_range.replace(0, np.nan)
    close_pos = (close - low) / safe_range

    # Ranking causal de horas de baja liquidez: media móvil de volumen por hora
    # sobre una ventana temporal de 60 días (solo pasado), comparada entre las
    # 24 horas para quedarnos con las `low_liq_hours` de menor volumen medio.
    hours = df.index.hour
    hourly_avg = pd.DataFrame(index=df.index)
    for h in range(24):
        mask = hours == h
        vol_h = volume.where(mask)
        hourly_avg[h] = vol_h.rolling("60D", min_periods=1).mean()

    ranks = hourly_avg.rank(axis=1, method="first", ascending=True)
    is_low_liq_matrix = ranks <= low_liq_hours

    hour_avg_vol = pd.Series(np.nan, index=df.index)
    hour_rank = pd.Series(np.nan, index=df.index)
    is_low_liq_hour = pd.Series(False, index=df.index)
    for h in range(24):
        sel = hours == h
        if sel.any():
            hour_avg_vol[sel] = hourly_avg.loc[sel, h]
            hour_rank[sel] = ranks.loc[sel, h]
            is_low_liq_hour[sel] = is_low_liq_matrix.loc[sel, h]

    bearish_bar = close < open_

    raw_signal = (
        is_low_liq_hour
        & bearish_bar
        & (bar_range > exp_mult * atr)
        & (volume <= vol_mult * vol_ma)
        & (close_pos <= (1.0 / 3.0))
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_expansion"] = range_expansion
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["hour_avg_vol"] = hour_avg_vol
    out["hour_rank"] = hour_rank
    out["is_low_liq_hour"] = is_low_liq_hour.astype(int)
    out["bearish_bar"] = bearish_bar.astype(int)
    out["raw_signal"] = raw_signal.astype(int)
    return out


def generate_signals(df, exp_mult, vol_mult, atr_period, hold_bars, low_liq_hours):
    ind = indicators(df, exp_mult, vol_mult, atr_period, hold_bars, low_liq_hours)
    raw_signal = ind["raw_signal"].astype(bool)
    atr = ind["atr"]
    is_low_liq_hour = ind["is_low_liq_hour"].astype(bool)
    high = df["high"]
    low = df["low"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_vals = raw_signal.to_numpy()
    low_vals = low.to_numpy()
    high_vals = high.to_numpy()
    atr_vals = atr.to_numpy()
    is_low_liq_vals = is_low_liq_hour.to_numpy()

    in_position = False
    bars_held = 0
    target_price = np.nan
    stop_price = np.nan

    for i in range(1, n):
        if not in_position:
            # Señal generada en la barra anterior -> entrada en la apertura actual.
            if raw_vals[i - 1]:
                entries.iat[i] = True
                in_position = True
                bars_held = 0
                sig_low = low_vals[i - 1]
                sig_high = high_vals[i - 1]
                sig_range = sig_high - sig_low
                target_price = sig_low + 0.5 * sig_range
                sig_atr = atr_vals[i - 1]
                if np.isnan(sig_atr):
                    sig_atr = 0.0
                stop_price = sig_low - 0.5 * sig_atr
        else:
            bars_held += 1
            hit_target = high_vals[i] >= target_price
            hit_stop = low_vals[i] <= stop_price
            hit_hold = bars_held >= hold_bars
            session_ended = not is_low_liq_vals[i]

            if hit_target or hit_stop or hit_hold or session_ended:
                exits.iat[i] = True
                in_position = False

    return entries, exits