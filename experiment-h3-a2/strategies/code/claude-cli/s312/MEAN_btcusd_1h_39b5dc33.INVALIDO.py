import pandas as pd
import numpy as np

PARAM_SPACE = {
    "spike_mult": (1.2, 4.0, "float"),
    "tick_mult": (1.2, 4.0, "float"),
    "range_n": (10, 60, "int"),
    "sma_n": (20, 150, "int"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, spike_mult, tick_mult, range_n, sma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rng = high - low

    # Media del rango de las range_n barras ANTERIORES a la barra previa
    # (shift(2): excluye tanto la barra actual como la barra previa/pico).
    rng_avg_prior = rng.rolling(range_n).mean().shift(2)

    # Media del volumen de tics de las range_n barras ANTERIORES a la barra
    # previa (excluye el propio pico, para no inflar su propia referencia).
    vol_avg_prior_prev = volume.rolling(range_n).mean().shift(2)

    # Media del volumen de tics de las range_n barras anteriores a la ACTUAL
    # (excluye la barra actual, para no comparar la barra consigo misma).
    vol_avg_prior_curr = volume.rolling(range_n).mean().shift(1)

    sma_close = close.rolling(sma_n).mean()

    prev_bearish_bool = close.shift(1) < open_.shift(1)
    prev_range = rng.shift(1)
    prev_volume = volume.shift(1)

    spike_range_ratio = prev_range / rng_avg_prior
    spike_tick_ratio = prev_volume / vol_avg_prior_prev
    cascade_ratio = volume / vol_avg_prior_curr

    spike_range_bool = prev_range > (spike_mult * rng_avg_prior)
    spike_tick_bool = prev_volume > (tick_mult * vol_avg_prior_prev)
    cascade_over_bool = volume < vol_avg_prior_curr
    structure_intact_bool = close > sma_close

    entry_signal_bool = (
        prev_bearish_bool
        & spike_range_bool
        & spike_tick_bool
        & cascade_over_bool
        & structure_intact_bool
    )

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["range_avg_prior"] = rng_avg_prior
    out["volume_avg_prior_prev"] = vol_avg_prior_prev
    out["volume_avg_prior_curr"] = vol_avg_prior_curr
    out["sma_close"] = sma_close
    out["prev_bearish"] = prev_bearish_bool.astype(float)
    out["spike_range_ratio"] = spike_range_ratio
    out["spike_tick_ratio"] = spike_tick_ratio
    out["cascade_ratio"] = cascade_ratio
    out["spike_range_cond"] = spike_range_bool.astype(float)
    out["spike_tick_cond"] = spike_tick_bool.astype(float)
    out["cascade_over_cond"] = cascade_over_bool.astype(float)
    out["structure_intact_cond"] = structure_intact_bool.astype(float)
    out["entry_signal"] = entry_signal_bool.astype(float)
    out["cascade_high"] = high.shift(1)
    out["cascade_low"] = low.shift(1)

    return out


def generate_signals(df, spike_mult, tick_mult, range_n, sma_n, hold_max):
    ind = indicators(df, spike_mult, tick_mult, range_n, sma_n, hold_max)

    entry_signal = ind["entry_signal"].fillna(0.0).astype(bool).to_numpy()
    cascade_high = ind["cascade_high"].to_numpy()
    cascade_low = ind["cascade_low"].to_numpy()
    close_vals = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    trade_high = np.nan
    trade_low = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                trade_high = cascade_high[i]
                trade_low = cascade_low[i]
        else:
            bars_held += 1
            c = close_vals[i]
            if c > trade_high or c < trade_low or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits