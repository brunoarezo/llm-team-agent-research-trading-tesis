import numpy as np
import pandas as pd

PARAM_SPACE = {
    "N": (5, 30, "int"),               # barras de 4h para el rango (12 ~ 2 dias)
    "pct_extreme": (0.05, 0.30, "float"),  # fraccion inferior del rango que cuenta como "extremo"
    "atr_period": (10, 40, "int"),     # periodo del ATR de 4h
    "atr_mult": (1.0, 3.0, "float"),   # multiplo del ATR exigido al rango verdadero de la barra / para el stop
    "hold_bars": (3, 12, "int"),       # maximo de barras de 4h en posicion (6 = 1 dia)
}


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, N, pct_extreme, atr_period, atr_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    range_high = high.rolling(window=N, min_periods=N).max()
    range_low = low.rolling(window=N, min_periods=N).min()
    range_width = (range_high - range_low)
    range_mid = (range_high + range_low) / 2.0

    safe_width = range_width.where(range_width != 0)
    close_pos = (close - range_low) / safe_width

    tr = _true_range(high, low, close)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    vol_median = volume.rolling(window=20, min_periods=20).median()

    out = pd.DataFrame(index=df.index)
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["range_mid"] = range_mid
    out["close_pos"] = close_pos
    out["true_range"] = tr
    out["atr"] = atr
    out["vol_median"] = vol_median
    return out


def generate_signals(df, N, pct_extreme, atr_period, atr_mult, hold_bars):
    ind = indicators(df, N, pct_extreme, atr_period, atr_mult, hold_bars)

    close = df["close"].to_numpy(dtype=float, copy=True)
    low = df["low"].to_numpy(dtype=float, copy=True)
    volume = df["volume"].to_numpy(dtype=float, copy=True)

    close_pos = ind["close_pos"].to_numpy(dtype=float, copy=True)
    true_range = ind["true_range"].to_numpy(dtype=float, copy=True)
    atr = ind["atr"].to_numpy(dtype=float, copy=True)
    range_mid = ind["range_mid"].to_numpy(dtype=float, copy=True)
    vol_median = ind["vol_median"].to_numpy(dtype=float, copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    warmup = max(N, atr_period, 20)

    in_position = False
    entry_low = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for i in range(n):
        if i < warmup:
            continue

        if not in_position:
            valid = (
                not np.isnan(close_pos[i])
                and not np.isnan(true_range[i])
                and not np.isnan(atr[i])
                and not np.isnan(vol_median[i])
            )
            if valid:
                cond_extreme = close_pos[i] <= pct_extreme
                cond_range_burst = true_range[i] > (atr_mult * atr[i])
                cond_volume = volume[i] > vol_median[i]

                if cond_extreme and cond_range_burst and cond_volume:
                    entries[i] = True
                    in_position = True
                    entry_low = low[i]
                    entry_atr = atr[i]
                    bars_since_entry = 0
        else:
            bars_since_entry += 1

            cond_reclaim = (not np.isnan(range_mid[i])) and (close[i] > range_mid[i])
            cond_time = bars_since_entry >= hold_bars
            cond_stop = (not np.isnan(entry_atr)) and (
                close[i] < (entry_low - atr_mult * entry_atr)
            )

            if cond_reclaim or cond_time or cond_stop:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                entry_atr = np.nan
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s