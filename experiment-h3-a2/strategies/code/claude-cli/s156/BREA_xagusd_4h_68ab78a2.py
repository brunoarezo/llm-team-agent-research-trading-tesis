import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "contraccion_pct": (0.05, 0.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "ma_exit": (5, 50, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_rango, contraccion_pct, vol_mult, ma_exit, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de las n_rango barras previas a la actual (excluye la barra en curso).
    prior_high_max = high.shift(1).rolling(n_rango, min_periods=n_rango).max()
    prior_low_min = low.shift(1).rolling(n_rango, min_periods=n_rango).min()
    rango_n = prior_high_max - prior_low_min

    # Percentil causal del rango sobre las últimas 250 barras.
    contraccion_threshold = rango_n.rolling(
        250, min_periods=n_rango
    ).quantile(contraccion_pct)

    contraction = (rango_n < contraccion_threshold).astype(float)

    # Nivel de ruptura: máximo de las n_rango barras previas.
    breakout_level = prior_high_max

    # Media de volumen de tics de las n_rango barras previas (excluye la actual).
    avg_volume = volume.shift(1).rolling(n_rango, min_periods=n_rango).mean()
    volume_ratio = volume / avg_volume

    # Media móvil de salida.
    ma_exit_line = close.rolling(ma_exit, min_periods=ma_exit).mean()

    out = pd.DataFrame(
        {
            "rango_n": rango_n,
            "contraccion_threshold": contraccion_threshold,
            "contraction": contraction,
            "breakout_level": breakout_level,
            "invalidation_level": prior_low_min,
            "avg_volume": avg_volume,
            "volume_ratio": volume_ratio,
            "ma_exit_line": ma_exit_line,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, contraccion_pct, vol_mult, ma_exit, hold_max):
    ind = indicators(df, n_rango, contraccion_pct, vol_mult, ma_exit, hold_max)

    close = df["close"]
    volume = df["volume"]

    # Contracción vigente en la barra anterior (t-1) confirmada por ruptura en t.
    contraction_prev = ind["contraction"].shift(1).fillna(0).astype(bool)
    breakout_up = close > ind["breakout_level"]
    volume_confirm = volume > (vol_mult * ind["avg_volume"])

    raw_entries = (contraction_prev & breakout_up & volume_confirm).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    ma_exit_arr = ind["ma_exit_line"].to_numpy()
    invalidation_arr = ind["invalidation_level"].to_numpy()
    raw_entries_arr = raw_entries.to_numpy()

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1
    invalidation_level = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_i
            ma_val = ma_exit_arr[i]
            cond_ma = (not np.isnan(ma_val)) and (close_arr[i] < ma_val)
            cond_hold = bars_held >= hold_max
            cond_inval = (not np.isnan(invalidation_level)) and (
                close_arr[i] < invalidation_level
            )
            if cond_ma or cond_hold or cond_inval:
                final_exits[i] = True
                in_pos = False

        if (not in_pos) and raw_entries_arr[i]:
            final_entries[i] = True
            in_pos = True
            entry_i = i
            invalidation_level = invalidation_arr[i]

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)
    return entries, exits