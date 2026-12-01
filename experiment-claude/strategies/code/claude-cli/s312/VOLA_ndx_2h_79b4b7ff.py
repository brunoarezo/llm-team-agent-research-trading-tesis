import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "tick_mult": (1.3, 3.5, "float"),
    "peak_lb": (3, 15, "int"),
    "sma_n": (20, 80, "int"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, vol_n, tick_mult, peak_lb, sma_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    vol_ma = volume.rolling(vol_n, min_periods=vol_n).mean()
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    peak_lb_i = int(peak_lb)

    # ¿hubo un pico de tics (volume > tick_mult * vol_ma) en alguna de las
    # últimas peak_lb barras (incluyendo la actual)?
    is_peak = (volume > tick_mult * vol_ma).astype(float)
    had_peak = is_peak.rolling(peak_lb_i, min_periods=1).max().astype(bool)

    # máximo del close en las últimas peak_lb barras (incluye la actual)
    rolling_high = close.rolling(peak_lb_i, min_periods=1).max()

    out = pd.DataFrame(index=df.index)
    out["vol_ma"] = vol_ma
    out["sma"] = sma
    out["is_tick_peak"] = is_peak
    out["had_recent_peak"] = had_peak.astype(float)
    out["rolling_high"] = rolling_high
    out["volume_normalized"] = (volume < vol_ma).astype(float)
    out["above_sma"] = (close > sma).astype(float)
    out["below_high"] = (close < rolling_high).astype(float)
    return out


def generate_signals(df, vol_n, tick_mult, peak_lb, sma_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    vol_ma = volume.rolling(vol_n, min_periods=vol_n).mean()
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    peak_lb_i = int(peak_lb)
    hold_max_i = int(hold_max)

    is_peak = volume > (tick_mult * vol_ma)
    # pico en alguna de las peak_lb barras PREVIAS (no cuenta la actual)
    had_recent_peak = is_peak.shift(1).rolling(peak_lb_i, min_periods=1).max().fillna(0).astype(bool)

    # máximo del close en las peak_lb barras previas (no incluye la actual)
    prior_high = close.shift(1).rolling(peak_lb_i, min_periods=peak_lb_i).max()

    volume_normalized = volume < vol_ma
    above_sma = close > sma
    below_prior_high = close < prior_high

    raw_entry = (
        had_recent_peak
        & volume_normalized
        & above_sma
        & below_prior_high
        & vol_ma.notna()
        & sma.notna()
        & prior_high.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_high_level = np.nan
    close_vals = close.values
    sma_vals = sma.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            exit_now = False
            if not np.isnan(entry_high_level) and close_vals[i] > entry_high_level:
                exit_now = True
            if not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                exit_now = True
            if bars_in_pos >= hold_max_i:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_high_level = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                # nivel de referencia de "recompuesta la exposición":
                # máximo de las peak_lb barras previas a la entrada
                entry_high_level = prior_high.iloc[i]

    return entries, exits