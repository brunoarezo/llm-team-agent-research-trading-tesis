import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "ma_n": (20, 150, "int"),
    "atr_n": (5, 30, "int"),
    "trail_atr": (1.0, 6.0, "float"),
}


def indicators(df, don_n, ma_n, atr_n, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian: máximo de las últimas don_n barras, sin incluir la
    # barra actual (shift(1) evita usar el propio high de la barra de señal).
    donchian_high = high.rolling(don_n).max().shift(1)

    # Media móvil de fondo/tendencia.
    ma = close.rolling(ma_n).mean()

    # ATR clásico (True Range + media móvil simple, sin datos futuros).
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    return pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "ma": ma,
            "atr": atr,
        },
        index=df.index,
    )


def generate_signals(df, don_n, ma_n, atr_n, trail_atr):
    ind = indicators(df, don_n, ma_n, atr_n, trail_atr)

    close = df["close"]
    donchian_high = ind["donchian_high"]
    ma = ind["ma"]
    atr = ind["atr"]

    raw_entry = (close > donchian_high) & (close > ma)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    atr_vals = atr.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    highest_close_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and not np.isnan(ma_vals[i]) and not np.isnan(atr_vals[i]):
                entries[i] = True
                in_position = True
                highest_close_since_entry = close_vals[i]
        else:
            # Actualiza el máximo alcanzado desde la entrada (solo con datos
            # hasta la barra actual, nunca futuros).
            if close_vals[i] > highest_close_since_entry:
                highest_close_since_entry = close_vals[i]

            trail_stop_level = highest_close_since_entry - trail_atr * atr_vals[i]

            cond_trail = close_vals[i] < trail_stop_level
            cond_ma = close_vals[i] < ma_vals[i]

            if cond_trail or cond_ma:
                exits[i] = True
                in_position = False
                highest_close_since_entry = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s