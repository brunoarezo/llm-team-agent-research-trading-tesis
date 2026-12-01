import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_in": (10, 80, "int"),
    "hold": (3, 30, "int"),
}


def indicators(df, w_in, hold):
    # Techo de ruptura: máximo de high en las w_in barras ya cerradas
    # anteriores a la barra actual (shift(1) excluye la barra en curso).
    rolling_high = df["high"].shift(1).rolling(window=w_in, min_periods=w_in).max()

    # Hora de broker de cada barra (para la segmentación por mesa de cobertura).
    hour = pd.Series(df.index.hour, index=df.index, dtype="float64")

    out = pd.DataFrame(index=df.index)
    out["H_break"] = rolling_high
    out["hour"] = hour
    out["dist_to_break"] = df["close"] - rolling_high
    return out


def generate_signals(df, w_in, hold):
    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    high = df["high"].to_numpy()
    hour = df.index.hour.to_numpy()

    H_break = (
        pd.Series(high).shift(1).rolling(window=w_in, min_periods=w_in).max().to_numpy()
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    ALLOWED_ENTRY_HOURS = (4, 8, 12)   # mesa de cobertura domestica canadiense cerrada
    FORBIDDEN_EXIT_HOUR = 0             # nunca se liquida en la barra de las 00:00

    in_position = False
    entry_idx = -1
    entry_low = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            stop_hit = close[t] < entry_low
            expired = bars_held >= hold

            if stop_hit or expired:
                if hour[t] == FORBIDDEN_EXIT_HOUR:
                    # se difiere al cierre de la barra de 04:00 siguiente
                    continue
                exits[t] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
            continue

        if (
            not np.isnan(H_break[t])
            and close[t] > H_break[t]
            and hour[t] in ALLOWED_ENTRY_HOURS
        ):
            entries[t] = True
            in_position = True
            entry_idx = t
            entry_low = low[t]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits