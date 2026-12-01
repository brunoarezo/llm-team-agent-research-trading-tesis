import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_mult": (0.3, 1.1, "float"),      # umbral de compresión de rango (base ~0.7)
    "exp_mult": (1.1, 2.3, "float"),       # umbral de expansión de rango (base ~1.5)
    "vol_mult": (0.8, 2.0, "float"),       # umbral de volumen de tics (base ~1.3)
    "lookback": (10, 40, "int"),           # ventana de medias de rango/volumen (base ~20)
    "stop_atr_mult": (0.1, 1.2, "float"),  # múltiplo de ATR(14) para el stop (base ~0.5)
}


def indicators(df, comp_mult, exp_mult, vol_mult, lookback, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rng = high - low
    avg_range = rng.rolling(window=lookback, min_periods=lookback).mean()
    avg_volume = volume.rolling(window=lookback, min_periods=lookback).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    compressed = (rng < comp_mult * avg_range).astype(float)
    expansion_down = ((rng > exp_mult * avg_range) & (close < open_)).astype(float)
    volume_spike = (volume > vol_mult * avg_volume).astype(float)

    return pd.DataFrame(
        {
            "range": rng,
            "avg_range": avg_range,
            "avg_volume": avg_volume,
            "atr14": atr14,
            "compressed": compressed,
            "expansion_down": expansion_down,
            "volume_spike": volume_spike,
        },
        index=df.index,
    )


def generate_signals(df, comp_mult, exp_mult, vol_mult, lookback, stop_atr_mult):
    ind = indicators(df, comp_mult, exp_mult, vol_mult, lookback, stop_atr_mult)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    compressed_prev = ind["compressed"].shift(1).fillna(0).astype(bool)
    expansion_now = ind["expansion_down"].fillna(0).astype(bool)
    no_volume_spike = ind["volume_spike"].fillna(1).astype(bool) == False

    raw_signal = compressed_prev & expansion_now & no_volume_spike

    # entrada en la apertura de t+1
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    # niveles de referencia congelados en la barra de expansión (t_entrada - 1),
    # propagados hacia adelante solo con datos ya conocidos (ffill es causal)
    ref_high_at_entry = high.shift(1)
    ref_low_at_entry = low.shift(1)
    ref_atr_at_entry = ind["atr14"].shift(1)

    ref_high = pd.Series(
        np.where(entries, ref_high_at_entry, np.nan), index=df.index
    ).ffill()
    ref_low = pd.Series(
        np.where(entries, ref_low_at_entry, np.nan), index=df.index
    ).ffill()
    ref_atr = pd.Series(
        np.where(entries, ref_atr_at_entry, np.nan), index=df.index
    ).ffill()

    stop_level = ref_low - stop_atr_mult * ref_atr

    entry_id = entries.cumsum()
    has_entered = entry_id > 0
    bars_since_entry = entries.groupby(entry_id).cumcount()
    bars_since_entry = pd.Series(bars_since_entry.values, index=df.index)
    bars_since_entry = bars_since_entry.where(has_entered, 0)

    exit_recover = close > ref_high
    exit_time = (bars_since_entry >= 8) & has_entered
    exit_stop = close < stop_level

    exits = (exit_recover | exit_time | exit_stop) & has_entered
    exits = exits.fillna(False).astype(bool)
    entries = entries.fillna(False).astype(bool)

    return entries, exits