import pandas as pd
import numpy as np

PARAM_SPACE = {
    "u": (1.5, 2.3, "float"),
    "W": (12, 36, "int"),
    "H": (12, 36, "int"),
}


def indicators(df, u, W, H):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.shift(1).rolling(window=14, min_periods=14).mean()

    threshold = u * atr

    is_broker_midnight = df.index.hour == 0

    rolling_min_close = close.shift(1).rolling(window=W, min_periods=W).min()
    rolling_sma20 = close.rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr14"] = atr
    out["threshold"] = threshold
    out["close_above_open"] = (close > open_).astype(float)
    out["close_above_prev_close"] = (close > prev_close).astype(float)
    out["is_midnight"] = is_broker_midnight.astype(float)
    out["rolling_min_close_W"] = rolling_min_close
    out["rolling_sma20"] = rolling_sma20

    return out


def generate_signals(df, u, W, H):
    ind = indicators(df, u, W, H)

    close = df["close"]
    n = len(df)
    is_midnight = ind["is_midnight"].values.astype(bool)

    raw_entry = (
        (ind["true_range"] > ind["threshold"])
        & ind["close_above_open"].astype(bool)
        & ind["close_above_prev_close"].astype(bool)
    )
    raw_entry = raw_entry & ind["threshold"].notna()

    # La barra de decision nunca puede ser la de hora de broker 00:00:
    # si la senal cae ahi, se descarta (no se posterga).
    raw_entry = raw_entry & (~is_midnight)
    raw_entry = raw_entry.fillna(False).to_numpy()

    close_vals = close.to_numpy()
    rolling_min_close_W = ind["rolling_min_close_W"].to_numpy()
    rolling_sma20 = ind["rolling_sma20"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    pending_exit_idx = -1  # salida disparada en una barra de medianoche,
    # trasladada a la siguiente barra operable

    for i in range(n):
        # Si hay una salida pendiente trasladada desde una barra de
        # medianoche anterior, se ejecuta en esta barra (la primera
        # barra operable siguiente), antes de evaluar cualquier otra cosa.
        if pending_exit_idx != -1:
            exits[i] = True
            in_position = False
            entry_idx = -1
            pending_exit_idx = -1
            continue

        if in_position:
            bars_held = i - entry_idx

            cond_a = (
                not np.isnan(rolling_min_close_W[i])
                and close_vals[i] < rolling_min_close_W[i]
            )
            cond_b = (
                not np.isnan(rolling_sma20[i])
                and close_vals[i] < rolling_sma20[i]
            )
            cond_c = bars_held >= H

            if cond_a or cond_b or cond_c:
                if is_midnight[i]:
                    # La salida no se ejecuta en la barra de medianoche:
                    # se traslada al cierre de la barra siguiente operable.
                    pending_exit_idx = i
                else:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
            continue

        # Solo se evalua entrada si no hay posicion abierta.
        if raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s