import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (8, 45, "int"),
    "p": (0.15, 0.75, "float"),
    "hold": (14, 70, "int"),
}


def indicators(df, n, p, hold):
    close = df["close"]
    high = df["high"]

    prev_high = high.shift(1)
    push = (close > prev_high).astype(float)
    # if prev_high is NaN (first bar), push is False already via comparison -> NaN -> False
    push = push.where(prev_high.notna(), 0.0)

    E = push.rolling(window=n, min_periods=n).mean()

    # Percentil de E_t respecto a las 500 barras cerradas ANTERIORES a t (no incluye t)
    ref_window = 500
    E_prev = E.shift(1)
    threshold = E_prev.rolling(window=ref_window, min_periods=ref_window).quantile(1 - p)

    out = pd.DataFrame(index=df.index)
    out["push"] = push
    out["E"] = E
    out["threshold"] = threshold
    return out


def generate_signals(df, n, p, hold):
    close = df["close"]
    high = df["high"]
    idx = df.index

    prev_high = high.shift(1)
    push = (close > prev_high).astype(float)
    push = push.where(prev_high.notna(), 0.0)

    E = push.rolling(window=n, min_periods=n).mean()

    ref_window = 500
    E_prev = E.shift(1)
    threshold = E_prev.rolling(window=ref_window, min_periods=ref_window).quantile(1 - p)

    raw_signal = (E >= threshold) & E.notna() & threshold.notna()

    # Hora de broker: usar el índice de fecha (asumido tz del broker)
    hour = idx.hour if hasattr(idx, "hour") else pd.Series(idx).dt.hour.values

    is_midnight = pd.Series(hour, index=idx) == 0

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_pos = None
    n_bars = len(idx)

    i = 0
    while i < n_bars:
        if not in_position:
            if raw_signal.iloc[i]:
                if is_midnight.iloc[i]:
                    # posponer a la barra de 04:00 siguiente; se descarta si ya no se cumple
                    j = i + 1
                    if j < n_bars and not is_midnight.iloc[j]:
                        if raw_signal.iloc[j]:
                            entries.iloc[j] = True
                            in_position = True
                            entry_pos = j
                            i = j
                else:
                    entries.iloc[i] = True
                    in_position = True
                    entry_pos = i
        else:
            exit_pos = entry_pos + hold
            if exit_pos < n_bars:
                if is_midnight.iloc[exit_pos]:
                    # posponer salida a la barra de 04:00 siguiente
                    j = exit_pos + 1
                    if j < n_bars:
                        exit_pos = j
                    else:
                        exit_pos = None
                if exit_pos is not None and exit_pos < n_bars and i == exit_pos:
                    exits.iloc[exit_pos] = True
                    in_position = False
                    entry_pos = None
            else:
                # no hay barra suficiente para cerrar dentro del rango de datos
                pass
        i += 1

    return entries, exits