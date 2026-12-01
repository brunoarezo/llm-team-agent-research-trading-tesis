import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (7, 25, "int"),
    "lookback_len": (30, 120, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "chan_len": (10, 40, "int"),
    "exp_k": (1.0, 2.5, "float"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, atr_len, lookback_len, comp_pct, chan_len, exp_k):
    atr = _atr(df, atr_len)
    atr_prev = atr.shift(1)

    # Percentil rolling de la propia distribución de ATR, usando solo
    # información ya cerrada (shift(1) excluye la barra actual).
    comp_threshold = atr.shift(1).rolling(lookback_len, min_periods=lookback_len).quantile(
        comp_pct / 100.0
    )

    was_compressed = atr_prev < comp_threshold

    chan_high = df["high"].shift(1).rolling(chan_len, min_periods=chan_len).max()
    chan_low = df["low"].shift(1).rolling(chan_len, min_periods=chan_len).min()

    bar_range = df["high"] - df["low"]
    expansion = bar_range > (exp_k * atr_prev)
    breakout_up = df["close"] > chan_high

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["comp_threshold"] = comp_threshold
    out["was_compressed"] = was_compressed.astype(float)
    out["chan_high"] = chan_high
    out["chan_low"] = chan_low
    out["bar_range"] = bar_range
    out["expansion"] = expansion.astype(float)
    out["breakout_up"] = breakout_up.astype(float)
    return out


def generate_signals(df, atr_len, lookback_len, comp_pct, chan_len, exp_k):
    ind = indicators(df, atr_len, lookback_len, comp_pct, chan_len, exp_k)

    entries = (
        (ind["was_compressed"] > 0)
        & (ind["breakout_up"] > 0)
        & (ind["expansion"] > 0)
    ).fillna(False)

    chan_low = ind["chan_low"]
    exit_break = (df["close"] < chan_low).fillna(False)

    # Salida temporal: tras hold_max barras desde la entrada.
    hold_max = chan_len  # uso del propio chan_len como horizonte de tiempo máximo,
    # evita añadir un sexto parámetro libre manteniendo coherencia con la escala del canal.

    exits = exit_break.copy()
    in_position = False
    bars_in_trade = 0
    entries_vals = entries.values
    exit_break_vals = exit_break.values
    exits_vals = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if exit_break_vals[i] or bars_in_trade >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_vals[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits