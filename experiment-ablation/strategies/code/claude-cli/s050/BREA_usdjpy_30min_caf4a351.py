import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_narrow": (0.2, 1.0, "float"),
    "k_target": (0.3, 2.0, "float"),
    "atr_period": (10, 35, "int"),
    "vol_lookback": (5, 25, "int"),
}


def _session_masks(index):
    hours = index.hour
    asian_mask = hours < 6
    entry_window_mask = (hours >= 6) & (hours < 12)
    force_exit_mask = hours >= 20
    return asian_mask, entry_window_mask, force_exit_mask


def _daily_atr(df, atr_period):
    daily = df.resample("D").agg({"high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(subset=["high", "low", "close"])
    prev_close = daily["close"].shift(1)
    tr1 = daily["high"] - daily["low"]
    tr2 = (daily["high"] - prev_close).abs()
    tr3 = (daily["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # se desplaza un dia completo: el ATR usado en el dia D solo usa datos
    # hasta el cierre del dia D-1, nunca el rango (todavia incompleto) del dia D
    atr_shifted = atr.shift(1)
    return atr_shifted


def indicators(df, k_narrow, k_target, atr_period, vol_lookback):
    idx = df.index
    day_key = idx.normalize()
    asian_mask, entry_window_mask, force_exit_mask = _session_masks(idx)

    high_asian_only = pd.Series(
        np.where(asian_mask, df["high"].to_numpy(), np.nan), index=idx
    )
    low_asian_only = pd.Series(
        np.where(asian_mask, df["low"].to_numpy(), np.nan), index=idx
    )

    # maximo/minimo progresivo dentro de la sesion asiatica, congelado
    # (forward-fill) una vez terminada la sesion a las 06:00 UTC
    asian_high = high_asian_only.groupby(day_key).cummax()
    asian_high = asian_high.groupby(day_key).ffill()
    asian_low = low_asian_only.groupby(day_key).cummin()
    asian_low = asian_low.groupby(day_key).ffill()

    range_amplitude = asian_high - asian_low

    atr_daily_shifted = _daily_atr(df, atr_period)
    atr_intraday = pd.Series(day_key, index=idx).map(atr_daily_shifted)

    vol_median = df["volume"].rolling(vol_lookback, min_periods=vol_lookback).median()
    volume_ok = df["volume"] > vol_median

    narrow_range = range_amplitude < (k_narrow * atr_intraday)

    out = pd.DataFrame(
        {
            "asian_high": asian_high,
            "asian_low": asian_low,
            "range_amplitude": range_amplitude,
            "atr_daily": atr_intraday,
            "vol_median": vol_median,
            "narrow_range": narrow_range.astype(float),
            "volume_ok": volume_ok.astype(float),
            "entry_window": pd.Series(entry_window_mask, index=idx).astype(float),
            "force_exit_window": pd.Series(force_exit_mask, index=idx).astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, k_narrow, k_target, atr_period, vol_lookback):
    ind = indicators(df, k_narrow, k_target, atr_period, vol_lookback)

    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()

    asian_high = ind["asian_high"].to_numpy()
    asian_low = ind["asian_low"].to_numpy()
    range_amplitude = ind["range_amplitude"].to_numpy()
    narrow_range = ind["narrow_range"].to_numpy() > 0.5
    volume_ok = ind["volume_ok"].to_numpy() > 0.5
    entry_window = ind["entry_window"].to_numpy() > 0.5
    force_exit_window = ind["force_exit_window"].to_numpy() > 0.5

    day_key = df.index.normalize().to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entered_today = False
    current_day = None
    target = 0.0
    stop = 0.0

    for i in range(n):
        day = day_key[i]
        if day != current_day:
            current_day = day
            entered_today = False

        if in_position:
            hit_target = highs[i] >= target
            hit_stop = lows[i] <= stop
            hit_time = force_exit_window[i]
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
            continue

        if (
            not entered_today
            and entry_window[i]
            and narrow_range[i]
            and volume_ok[i]
            and not np.isnan(asian_high[i])
            and not np.isnan(asian_low[i])
            and closes[i] > asian_high[i]
        ):
            entries[i] = True
            in_position = True
            entered_today = True
            entry_price = closes[i]
            target = entry_price + k_target * range_amplitude[i]
            stop = (asian_high[i] + asian_low[i]) / 2.0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s