import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.0, 3.0, "float"),
    "tick_ratio": (0.3, 1.0, "float"),
    "close_frac": (0.15, 0.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, range_mult, tick_ratio, close_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    rng = high - low

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = true_range.rolling(window=20, min_periods=20).mean()

    close_pos = (close - low) / rng.replace(0, np.nan)
    vol_max20 = volume.rolling(window=20, min_periods=20).max()
    vol_ratio_prev = volume / volume.shift(1).replace(0, np.nan)

    low_prev = low.shift(1)
    mid_prev = low_prev + rng.shift(1) / 2.0

    out = pd.DataFrame(
        {
            "range": rng,
            "atr20": atr20,
            "close_pos": close_pos,
            "vol_max20": vol_max20,
            "vol_ratio_prev": vol_ratio_prev,
            "low_prev": low_prev,
            "mid_prev": mid_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_mult, tick_ratio, close_frac, hold_max):
    ind = indicators(df, range_mult, tick_ratio, close_frac, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # --- Barra A (referenciada desde la barra actual B = t, A = t-1) ---
    rng_A = ind["range"].shift(1)
    atr_A = ind["atr20"].shift(1)
    close_pos_A = ind["close_pos"].shift(1)
    vol_A = volume.shift(1)
    vol_max20_A = ind["vol_max20"].shift(1)
    low_A = low.shift(1)
    mid_A = low_A + rng_A / 2.0

    # A: rango extremo, cierre en tercio inferior, volumen en máximo de 20 barras
    is_bar_A = (
        (rng_A > range_mult * atr_A)
        & (close_pos_A <= close_frac)
        & (vol_A >= vol_max20_A)
    )

    # B: contracción de actividad respecto a A, sin perforar el mínimo de A
    contraction_ok = volume < tick_ratio * vol_A
    no_new_low = close >= low_A

    entries = (is_bar_A & contraction_ok & no_new_low).fillna(False)

    # --- Referencias de la operación abierta (propagadas desde la barra de entrada) ---
    n = len(df)
    pos_idx = pd.Series(np.arange(n), index=df.index)
    last_entry_pos = pos_idx.where(entries).ffill()
    bars_since_entry = pos_idx - last_entry_pos

    entry_low_ref = low_A.where(entries).ffill()
    entry_mid_ref = mid_A.where(entries).ffill()
    has_ref = entry_low_ref.notna() & entry_mid_ref.notna()

    take_profit = (close >= entry_mid_ref) & (bars_since_entry >= 1)
    time_exit = (bars_since_entry >= hold_max) & (bars_since_entry >= 1)
    invalidation = close < entry_low_ref

    exits = ((take_profit | time_exit | invalidation) & has_ref).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits