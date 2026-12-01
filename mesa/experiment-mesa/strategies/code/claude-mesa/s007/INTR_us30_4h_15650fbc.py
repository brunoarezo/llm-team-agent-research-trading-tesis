import pandas as pd
import numpy as np

PARAM_SPACE = {
    "loc_c": (0.55, 0.95, "float"),
    "stop_atr": (2.5, 6.5, "float"),
    "n_vol": (10, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, loc_c, stop_atr, n_vol):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    tr = _true_range(df)
    atr14 = tr.rolling(14, min_periods=14).mean()

    rng = high - low
    loc = (close - low) / rng.replace(0.0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)
    is_block = hour == 12

    # Volumen del bloque de las 12:00 (NaN en el resto de horas)
    vol_block = volume.where(is_block)
    # Mediana de las n_vol fechas anteriores de bloques 12:00 (sin incluir la actual)
    vol_block_only = vol_block.dropna()
    vol_median_only = vol_block_only.rolling(n_vol, min_periods=n_vol).median().shift(1)
    vol_median = vol_median_only.reindex(df.index)
    vol_median = vol_median.ffill()

    vol_ratio = volume / vol_median.replace(0.0, np.nan)

    mag_ratio = rng / atr14.replace(0.0, np.nan)

    out = pd.DataFrame({
        "atr14": atr14,
        "rng": rng,
        "loc": loc,
        "vol_ratio": vol_ratio,
        "mag_ratio": mag_ratio,
        "is_block_12": is_block.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, loc_c, stop_atr, n_vol):
    n = len(df)
    ind = indicators(df, loc_c, stop_atr, n_vol)

    hour = pd.Series(df.index.hour, index=df.index)
    is_12 = (hour == 12).to_numpy()
    is_16 = (hour == 16).to_numpy()

    valid_rng = (df["high"].to_numpy() > df["low"].to_numpy())

    loc = ind["loc"].to_numpy()
    mag_ratio = ind["mag_ratio"].to_numpy()
    vol_ratio = ind["vol_ratio"].to_numpy()
    atr14 = ind["atr14"].to_numpy()

    half = 0.12
    band_lo = loc_c - half
    band_hi = loc_c + half

    cond_mag = mag_ratio >= 0.6
    cond_band = (loc >= band_lo) & (loc <= band_hi)
    cond_part = vol_ratio <= 1.15

    signal_12 = (
        is_12
        & valid_rng
        & cond_mag
        & cond_band
        & cond_part
        & ~np.isnan(loc)
        & ~np.isnan(mag_ratio)
        & ~np.isnan(vol_ratio)
    )

    open_arr = df["open"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    hour_arr = hour.to_numpy()
    allowed_hours = {4, 8, 12, 16, 20}

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pos_stop_level = np.nan
    bars_in_trade = 0
    max_bars = 20

    i = 0
    while i < n:
        if not in_position:
            # Señal generada en el bloque 12:00 de hoy, entrada en el bloque 16:00 de hoy
            if i > 0 and signal_12[i - 1] and is_16[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                entry_open = open_arr[i]
                atr_entry = atr14[i - 1] if i - 1 >= 0 else np.nan
                if np.isnan(atr_entry):
                    pos_stop_level = -np.inf
                else:
                    pos_stop_level = entry_open - stop_atr * atr_entry
        else:
            if hour_arr[i] in allowed_hours:
                bars_in_trade += 1
                hit_stop = low_arr[i] <= pos_stop_level
                hit_time = bars_in_trade >= max_bars
                if hit_stop or hit_time:
                    exits[i] = True
                    in_position = False
                    pos_stop_level = np.nan
                    bars_in_trade = 0
        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s