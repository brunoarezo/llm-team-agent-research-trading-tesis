import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (8, 32, "int"),
    "base_window": (96, 768, "int"),
    "spike_mult": (1.6, 3.5, "float"),
    "drop_bars": (4, 16, "int"),
    "hold_bars": (4, 32, "int"),
}


def indicators(df, vol_window, base_window, spike_mult, drop_bars, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada en ventana corta y su base (mediana) en ventana larga
    rv = log_ret.rolling(vol_window, min_periods=vol_window).std()
    base = rv.rolling(base_window, min_periods=base_window).median()
    ratio = rv / base

    # Rango reciente (drop_bars) para ubicar el close en el cuartil inferior
    roll_high = high.rolling(drop_bars, min_periods=drop_bars).max()
    roll_low = low.rolling(drop_bars, min_periods=drop_bars).min()
    rng = roll_high - roll_low
    pos_in_range = (close - roll_low) / rng.replace(0, np.nan)

    close_shift_drop = close.shift(drop_bars)

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "rv": rv,
            "base": base,
            "ratio": ratio,
            "roll_high": roll_high,
            "roll_low": roll_low,
            "pos_in_range": pos_in_range,
            "close_shift_drop": close_shift_drop,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, base_window, spike_mult, drop_bars, hold_bars):
    ind = indicators(df, vol_window, base_window, spike_mult, drop_bars, hold_bars)
    close = df["close"]

    rv = ind["rv"]
    base = ind["base"]
    pos_in_range = ind["pos_in_range"]
    close_shift_drop = ind["close_shift_drop"]

    valid = rv.notna() & base.notna() & pos_in_range.notna() & close_shift_drop.notna()

    vol_spike = rv >= base * spike_mult
    drop_condition = close < close_shift_drop
    lower_quartile = pos_in_range <= 0.25

    entries = valid & vol_spike & drop_condition & lower_quartile
    entries = entries.fillna(False)

    # Salida por normalización de volatilidad o por tiempo desde la última entrada
    vol_normalized = rv <= base * spike_mult * 0.6
    vol_normalized = vol_normalized.fillna(False)

    entry_groups = entries.cumsum()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - pd.Series(
        np.where(entries.values, np.arange(len(df)), np.nan), index=df.index
    ).ffill()
    bars_since_entry = bars_since_entry.fillna(np.inf)

    has_had_entry = entry_groups > 0
    time_exit = (bars_since_entry >= hold_bars) & has_had_entry

    exits = (vol_normalized & has_had_entry) | time_exit
    exits = exits.fillna(False)

    return entries, exits