import numpy as np
import pandas as pd

PARAM_SPACE = {
    "range_n": (10, 40, "int"),
    "spike_mult": (1.5, 4.0, "float"),
    "trigger_lookback": (2, 15, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, range_n, spike_mult, trigger_lookback, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low)
    # media de rango de las range_n barras previas (excluye la barra actual)
    avg_range_prev = rng.shift(1).rolling(window=range_n, min_periods=range_n).mean()

    is_spike = (rng > spike_mult * avg_range_prev).astype(float)

    close_before_spike = close.shift(1)

    sma_close = close.rolling(window=range_n, min_periods=range_n).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range_prev"] = avg_range_prev
    out["is_spike"] = is_spike
    out["close_before_spike"] = close_before_spike
    out["sma_close"] = sma_close
    return out


def generate_signals(df, range_n, spike_mult, trigger_lookback, hold_bars):
    ind = indicators(df, range_n, spike_mult, trigger_lookback, hold_bars)

    is_spike = ind["is_spike"].fillna(0).astype(bool)
    # hubo un pico en alguna de las últimas trigger_lookback barras (sin incluir la actual
    # de forma especial; se permite incluir la actual dentro de la ventana pasada, ya que
    # is_spike de la barra actual solo usa datos hasta la barra actual)
    spike_recent = (
        is_spike.rolling(window=trigger_lookback, min_periods=1).sum() > 0
    )

    rng = ind["range"]
    avg_range_prev_now = ind["avg_range_prev"]
    contraction = rng < avg_range_prev_now

    close = df["close"]
    below_pre_spike_close = close < ind["close_before_spike"]

    entries_raw = spike_recent & contraction & below_pre_spike_close
    entries_raw = entries_raw.fillna(False)

    valid = ind["avg_range_prev"].notna() & ind["sma_close"].notna()
    entries = (entries_raw & valid).copy()
    entries = entries.astype(bool)

    sma_close = ind["sma_close"]
    exit_by_recovery = (close > sma_close).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    exit_recovery_arr = exit_by_recovery.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for pos in entry_positions:
        limit = min(pos + hold_bars, n - 1)
        exit_pos = None
        for j in range(pos + 1, limit + 1):
            if exit_recovery_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits