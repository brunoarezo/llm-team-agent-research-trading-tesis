import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "breakout_period": (10, 50, "int"),
    "percentile_window": (20, 120, "int"),
    "percentile_threshold": (0.1, 0.5, "float"),
    "atr_mult_trail": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_period, breakout_period, percentile_window,
                percentile_threshold, atr_mult_trail):
    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Umbral de contracción: percentil (causal, solo pasado+presente) de la
    # distribución del ATR en la ventana de M periodos.
    atr_pct_threshold = atr.rolling(
        percentile_window, min_periods=percentile_window
    ).quantile(percentile_threshold)

    # Nivel de ruptura: máximo de las N barras PREVIAS (excluye la barra actual).
    breakout_level = df["high"].rolling(
        breakout_period, min_periods=breakout_period
    ).max().shift(1)

    contraction_margin = atr_pct_threshold - atr  # >0 => ATR contraído
    distance_to_breakout = df["close"] - breakout_level

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_threshold"] = atr_pct_threshold
    out["contraction_margin"] = contraction_margin
    out["breakout_level"] = breakout_level
    out["distance_to_breakout"] = distance_to_breakout
    # atr_mult_trail no altera ningún indicador continuo de entrada, solo se
    # usa en generate_signals para construir el trailing stop de salida.
    return out


def generate_signals(df, atr_period, breakout_period, percentile_window,
                      percentile_threshold, atr_mult_trail):
    ind = indicators(df, atr_period, breakout_period, percentile_window,
                      percentile_threshold, atr_mult_trail)

    atr = ind["atr"].to_numpy(copy=True)
    contraction_margin = ind["contraction_margin"].to_numpy(copy=True)
    breakout_level = ind["breakout_level"].to_numpy(copy=True)
    close = df["close"].to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry = (
        ~np.isnan(contraction_margin)
        & (contraction_margin > 0.0)
        & ~np.isnan(breakout_level)
        & (close > breakout_level)
    )

    in_position = False
    highest_close = -np.inf
    stop_price = -np.inf
    entry_breakout_level = -np.inf

    for i in range(n):
        if not in_position:
            if raw_entry[i] and not np.isnan(atr[i]):
                entries[i] = True
                in_position = True
                highest_close = close[i]
                entry_breakout_level = breakout_level[i]
                stop_price = highest_close - atr_mult_trail * atr[i]
        else:
            if close[i] > highest_close:
                highest_close = close[i]
            if not np.isnan(atr[i]):
                candidate_stop = highest_close - atr_mult_trail * atr[i]
                if candidate_stop > stop_price:
                    stop_price = candidate_stop

            if close[i] < stop_price or close[i] < entry_breakout_level:
                exits[i] = True
                in_position = False
                highest_close = -np.inf
                stop_price = -np.inf
                entry_breakout_level = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s