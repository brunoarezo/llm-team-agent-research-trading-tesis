import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_bloque_ini": (2, 10, "int"),
    "hora_bloque_fin": (8, 16, "int"),
    "mult_umbral": (0.1, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 12, "int"),
}


def _block_stats(df, hora_bloque_ini, hora_bloque_fin):
    lo = int(min(hora_bloque_ini, hora_bloque_fin))
    hi = int(max(hora_bloque_ini, hora_bloque_fin))

    idx = df.index
    hours = idx.hour
    dates = idx.normalize()

    in_block = (hours >= lo) & (hours <= hi)
    is_signal_bar = pd.Series(hours == hi, index=idx)

    o_masked = pd.Series(np.where(in_block, df["open"].values, np.nan), index=idx)
    h_masked = pd.Series(np.where(in_block, df["high"].values, np.nan), index=idx)
    l_masked = pd.Series(np.where(in_block, df["low"].values, np.nan), index=idx)
    c_masked = pd.Series(np.where(in_block, df["close"].values, np.nan), index=idx)

    anchor_open = pd.Series(np.where(hours == lo, df["open"].values, np.nan), index=idx)
    block_open_running = anchor_open.groupby(dates).ffill()

    block_high_running = h_masked.groupby(dates).cummax()
    block_low_running = l_masked.groupby(dates).cummin()
    block_close_running = c_masked

    block_return = block_close_running - block_open_running
    block_range = block_high_running - block_low_running
    close_pos = (block_close_running - block_low_running) / block_range.replace(0, np.nan)

    block_hours = hi - lo + 1

    return dates, is_signal_bar, block_return, block_range, close_pos, block_hours


def _atr_daily_lag_hourly(df, atr_n, dates):
    daily_o = df["open"].resample("1D").first()
    daily_h = df["high"].resample("1D").max()
    daily_l = df["low"].resample("1D").min()
    daily_c = df["close"].resample("1D").last()

    prev_close = daily_c.shift(1)
    tr = pd.concat(
        [
            daily_h - daily_l,
            (daily_h - prev_close).abs(),
            (daily_l - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_n, min_periods=1).mean()
    atr_daily_lag = atr_daily.shift(1)  # conocido antes de que empiece el dia en curso

    atr_lag_hourly = atr_daily_lag.reindex(dates)
    return pd.Series(atr_lag_hourly.values, index=df.index)


def indicators(df, hora_bloque_ini, hora_bloque_fin, mult_umbral, atr_n, hold_bars):
    dates, is_signal_bar, block_return, block_range, close_pos, block_hours = _block_stats(
        df, hora_bloque_ini, hora_bloque_fin
    )

    atr_lag_hourly = _atr_daily_lag_hourly(df, atr_n, dates)
    atr_threshold = atr_lag_hourly * (block_hours / 24.0)
    margin = block_return - mult_umbral * atr_threshold

    out = pd.DataFrame(index=df.index)
    out["block_return"] = block_return
    out["block_range"] = block_range
    out["close_pos_in_range"] = close_pos
    out["atr_daily_lag"] = atr_lag_hourly
    out["atr_threshold"] = atr_threshold
    out["margin"] = margin
    out["is_signal_bar"] = is_signal_bar.astype(int)

    return out


def generate_signals(df, hora_bloque_ini, hora_bloque_fin, mult_umbral, atr_n, hold_bars):
    ind = indicators(df, hora_bloque_ini, hora_bloque_fin, mult_umbral, atr_n, hold_bars)

    raw_cond = (
        (ind["is_signal_bar"] == 1)
        & ind["block_return"].notna()
        & ind["atr_threshold"].notna()
        & ind["close_pos_in_range"].notna()
        & (ind["block_return"] > mult_umbral * ind["atr_threshold"])
        & (ind["close_pos_in_range"] > (2.0 / 3.0))
    )

    entries = raw_cond.shift(1).fillna(False).astype(bool)

    dates = df.index.normalize()
    pos = np.arange(len(df))
    day_last_pos = pd.Series(pos, index=df.index).groupby(dates).transform("max")

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)
    if len(entry_positions) > 0:
        exit_positions = np.minimum(
            entry_positions + hold_bars, day_last_pos.values[entry_positions]
        )
        exit_positions = np.minimum(exit_positions, len(df) - 1).astype(int)
        exits.iloc[exit_positions] = True

    return entries, exits