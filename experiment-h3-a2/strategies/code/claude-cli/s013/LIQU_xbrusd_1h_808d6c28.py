import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "q_mult": (1.1, 2.5, "float"),
    "vol_lookback": (50, 200, "int"),
    "lower_third": (0.15, 0.45, "float"),
    "m_bars": (4, 15, "int"),
    "atr_mult": (0.2, 1.2, "float"),
}


def indicators(df, q_mult, vol_lookback, lower_third, m_bars, atr_mult):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    is_bearish = (close < open_)

    # secuencia de 3 bajistas consecutivas (barras cerradas ya, sin lookahead)
    bearish_seq3 = (
        is_bearish
        & is_bearish.shift(1).fillna(False)
        & is_bearish.shift(2).fillna(False)
    )

    # aceleracion de volumen: cada barra > la anterior, sobre las ultimas 3
    vol_increasing = (
        (volume > volume.shift(1))
        & (volume.shift(1) > volume.shift(2))
    )

    median_vol = volume.rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_above_median = volume > (q_mult * median_vol)

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng
    close_in_lower_third = close_pos_in_range < lower_third

    setup_condition = bearish_seq3 & vol_increasing & vol_above_median & close_in_lower_third

    # nivel de referencia: high de la primera barra de la secuencia de 3 (hace 2 barras)
    seq_start_high = high.shift(2)
    # low de la ultima barra de la secuencia (barra actual, la mas reciente cerrada)
    seq_end_low = low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    invalidation_level = seq_end_low - atr_mult * atr20

    out = pd.DataFrame(index=df.index)
    out["close_pos_in_range"] = close_pos_in_range
    out["vol_increasing"] = vol_increasing.astype(float)
    out["vol_above_median"] = vol_above_median.astype(float)
    out["bearish_seq3"] = bearish_seq3.astype(float)
    out["setup_condition"] = setup_condition.astype(float)
    out["seq_start_high"] = seq_start_high
    out["seq_end_low"] = seq_end_low
    out["atr20"] = atr20
    out["invalidation_level"] = invalidation_level
    return out


def generate_signals(df, q_mult, vol_lookback, lower_third, m_bars, atr_mult):
    ind = indicators(df, q_mult, vol_lookback, lower_third, m_bars, atr_mult)
    close = df["close"]

    setup_prev = ind["setup_condition"].shift(1).fillna(0).astype(bool)
    entries = setup_prev.copy()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.flatnonzero(entries.to_numpy())
    seq_start_high_vals = ind["seq_start_high"].to_numpy()
    seq_end_low_vals = ind["seq_end_low"].to_numpy()
    invalidation_vals = ind["invalidation_level"].to_numpy()
    close_vals = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for entry_pos in entry_idx_positions:
        # los niveles de referencia se fijan con la informacion disponible
        # en el momento de la entrada (calculada sobre barras ya cerradas
        # antes de la barra de entrada)
        ref_pos = entry_pos - 1
        if ref_pos < 0:
            continue
        target_high = seq_start_high_vals[ref_pos]
        invalidation_level = invalidation_vals[ref_pos]

        if np.isnan(target_high) or np.isnan(invalidation_level):
            continue

        deadline = min(entry_pos + m_bars, n - 1)
        exit_pos = deadline  # por defecto, salida por tiempo (b)

        for j in range(entry_pos, deadline + 1):
            c = close_vals[j]
            if c > target_high:
                exit_pos = j
                break
            if c < invalidation_level:
                exit_pos = j
                break

        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits