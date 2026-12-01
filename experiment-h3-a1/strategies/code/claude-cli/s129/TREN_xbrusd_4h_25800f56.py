import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 100, "int"),
    "rank_n": (10, 60, "int"),
    "pull_pct": (5.0, 40.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, fast_n, slow_n, rank_n, pull_pct, hold_max):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    # Filtro de tendencia de plazo largo: media rápida sobre media lenta
    # y precio sobre la media lenta.
    trend_active = (fast_ma > slow_ma) & (close > slow_ma)

    # Umbral de retroceso: percentil pull_pct de los cierres de las
    # últimas rank_n barras (incluyendo la barra actual ya cerrada).
    q = pull_pct / 100.0
    pull_threshold = close.rolling(rank_n).quantile(q)
    pullback = close < pull_threshold

    # Confirmación mínima de giro: el cierre actual supera al previo.
    turn_confirm = close > close.shift(1)

    raw_entry = trend_active & pullback & turn_confirm

    # Condiciones de salida.
    exit_ma_cross = close > fast_ma
    trend_end = fast_ma < slow_ma

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["pull_threshold"] = pull_threshold
    out["trend_active"] = trend_active.astype(float)
    out["pullback"] = pullback.astype(float)
    out["turn_confirm"] = turn_confirm.astype(float)
    out["raw_entry"] = raw_entry.astype(float)
    out["exit_ma_cross"] = exit_ma_cross.astype(float)
    out["trend_end"] = trend_end.astype(float)
    out["hold_max_bars"] = float(hold_max)

    return out


def generate_signals(df, fast_n, slow_n, rank_n, pull_pct, hold_max):
    ind = indicators(df, fast_n, slow_n, rank_n, pull_pct, hold_max)

    raw_entry = ind["raw_entry"].fillna(0.0).to_numpy().astype(bool)
    exit_ma_cross = ind["exit_ma_cross"].fillna(0.0).to_numpy().astype(bool)
    trend_end = ind["trend_end"].fillna(0.0).to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            if exit_ma_cross[i] or trend_end[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s