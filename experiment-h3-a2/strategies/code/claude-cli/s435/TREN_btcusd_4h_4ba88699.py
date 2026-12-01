import pandas as pd
import numpy as np

PARAM_SPACE = {
    "high_window": (10, 70, "int"),
    "count_window": (10, 50, "int"),
    "count_threshold": (2, 10, "int"),
    "dry_bars": (2, 15, "int"),
    "max_hold": (15, 80, "int"),
}


def indicators(df, high_window, count_window, count_threshold, dry_bars, max_hold):
    close = df["close"]

    # Máximo nuevo: el cierre actual es el mayor de los últimos high_window
    # cierres, usando solo información ya cerrada hasta la barra actual
    # (rolling max incluye la barra actual, nunca futuras).
    rolling_max = close.rolling(window=high_window, min_periods=high_window).max()
    is_new_high = (close >= rolling_max).astype(float)
    is_new_high = is_new_high.where(rolling_max.notna(), 0.0)

    # Conteo de máximos nuevos en las últimas count_window barras.
    new_high_count = is_new_high.rolling(window=count_window, min_periods=1).sum()

    # Barras consecutivas sin ningún máximo nuevo (sequía).
    # Se reinicia a 0 cada vez que hay un máximo nuevo.
    groups = is_new_high.eq(1.0).cumsum()
    dry_streak = is_new_high.groupby(groups).cumcount() if False else None

    # Implementación manual de racha sin usar groupby.cumcount (no existe
    # directamente); se calcula con un contador acumulado reiniciable.
    dry_streak_vals = np.zeros(len(is_new_high), dtype=float)
    streak = 0
    is_new_high_arr = is_new_high.to_numpy()
    for i in range(len(is_new_high_arr)):
        if is_new_high_arr[i] >= 1.0:
            streak = 0
        else:
            streak += 1
        dry_streak_vals[i] = streak
    dry_streak = pd.Series(dry_streak_vals, index=close.index)

    out = pd.DataFrame(
        {
            "is_new_high": is_new_high,
            "new_high_count": new_high_count,
            "dry_streak": dry_streak,
        },
        index=df.index,
    )
    return out


def generate_signals(df, high_window, count_window, count_threshold, dry_bars, max_hold):
    ind = indicators(df, high_window, count_window, count_threshold, dry_bars, max_hold)
    new_high_count = ind["new_high_count"]
    dry_streak = ind["dry_streak"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    nhc = new_high_count.to_numpy()
    ds = dry_streak.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            dry_exit = ds[i] >= dry_bars
            hold_exit = bars_in_trade >= max_hold
            if dry_exit or hold_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if nhc[i] >= count_threshold:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits