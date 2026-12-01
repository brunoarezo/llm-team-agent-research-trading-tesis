import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buffer_atr": (0.05, 1.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "atr_period": (5, 30, "int"),
    "vol_avg_period": (10, 40, "int"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, buffer_atr, vol_mult, atr_period, vol_avg_period, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    hour = df.index.hour
    asian_mask = hour < 6
    day_key = df.index.normalize()

    # Rango asiatico calculado de forma causal: acumulado maximo/minimo SOLO
    # dentro de la franja 00:00-06:00 de cada dia (cummax/cummin es trailing,
    # nunca mira hacia adelante). Fuera de esa franja queda NaN.
    asian_high_running = high.where(asian_mask).groupby(day_key).cummax()
    asian_low_running = low.where(asian_mask).groupby(day_key).cummin()

    # Una vez cerrada la sesion asiatica (ultimo valor valido a las 05:45),
    # ese valor se propaga hacia ADELANTE con ffill dentro del mismo dia.
    # ffill solo usa informacion pasada, nunca futura.
    asian_high = asian_high_running.groupby(day_key).ffill()
    asian_low = asian_low_running.groupby(day_key).ffill()

    # Volumen promedio de las N barras PREVIAS a la actual (excluye la barra
    # en curso para no mezclar el filtro de expansion con su propio valor).
    vol_avg_prev = volume.shift(1).rolling(vol_avg_period, min_periods=vol_avg_period).mean()

    breakout_level = asian_high + buffer_atr * atr
    dist_to_breakout = close - breakout_level
    vol_ratio = volume / vol_avg_prev

    out = pd.DataFrame(
        {
            "atr": atr,
            "asian_high": asian_high,
            "asian_low": asian_low,
            "breakout_level": breakout_level,
            "dist_to_breakout": dist_to_breakout,
            "vol_avg_prev": vol_avg_prev,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, buffer_atr, vol_mult, atr_period, vol_avg_period, hold_bars):
    ind = indicators(df, buffer_atr, vol_mult, atr_period, vol_avg_period, hold_bars)

    hour = df.index.hour
    entry_window = (hour >= 6) & (hour < 12)

    valid = ind["asian_high"].notna() & ind["atr"].notna() & ind["vol_avg_prev"].notna()
    breakout_cond = df["close"] > ind["breakout_level"]
    vol_cond = df["volume"] > (vol_mult * ind["vol_avg_prev"])

    raw_entries = (entry_window & valid & breakout_cond & vol_cond).fillna(False).to_numpy()

    close_arr = df["close"].to_numpy()
    asian_high_arr = ind["asian_high"].to_numpy()
    hour_arr = hour.to_numpy()

    n = len(df)
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            ah = asian_high_arr[i]
            invalidation = (not np.isnan(ah)) and (close_arr[i] < ah)
            forced_close = hour_arr[i] >= 20
            timed_out = bars_in_trade >= hold_bars

            if invalidation or forced_close or timed_out:
                final_exits[i] = True
                in_position = False
                bars_in_trade = 0

        if (not in_position) and raw_entries[i]:
            final_entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)
    return entries, exits