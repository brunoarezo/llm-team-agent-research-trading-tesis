import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_floor": (3, 20, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, n_floor, hold_bars):
    low = df["low"]
    close = df["close"]

    # Suelo de las n_floor barras previas (sin usar la barra actual).
    piso = low.shift(1).rolling(window=n_floor, min_periods=n_floor).min()
    close_prev = close.shift(1)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "piso": piso,
            "close_prev": close_prev,
            "hour": hour,
            "low": low,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_floor, hold_bars):
    n = len(df)
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    close_prev = df["close"].shift(1).to_numpy()
    piso = df["low"].shift(1).rolling(window=n_floor, min_periods=n_floor).min().to_numpy()
    hour = df.index.hour.to_numpy()

    cond_hour = np.isin(hour, [16, 20])
    cond_piso_valid = ~np.isnan(piso)
    cond1 = low < piso
    cond2 = close > piso
    cond3 = close < close_prev

    raw_signal = cond_hour & cond_piso_valid & cond1 & cond2 & cond3

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1

            # Salida anticipada: se pierde de verdad el nivel barrido.
            if hour[t] != 0 and close[t] < entry_low:
                exits[t] = True
                in_position = False
                continue

            # Salida programada tras hold_bars barras, saltando la barra 00:00.
            if bars_held >= hold_bars:
                if hour[t] == 0:
                    # no se cierra en la barra 00:00, se espera a la siguiente
                    continue
                exits[t] = True
                in_position = False
                continue
        else:
            if raw_signal[t]:
                entries[t] = True
                in_position = True
                entry_low = low[t]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s