import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_break": (10, 50, "int"),
    "n_exit": (5, 30, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "atr_k": (2.0, 6.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_break, n_exit, vol_mult, atr_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    donchian_high_break = prev_high.rolling(window=n_break, min_periods=n_break).max()
    donchian_low_exit = prev_low.rolling(window=n_exit, min_periods=n_exit).min()

    vol_median = volume.shift(1).rolling(window=n_break, min_periods=n_break).median()
    vol_ratio = volume / vol_median

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_break, min_periods=n_break).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_break"] = donchian_high_break
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr

    return out


def generate_signals(df, n_break, n_exit, vol_mult, atr_k, hold_max):
    ind = indicators(df, n_break, n_exit, vol_mult, atr_k, hold_max)

    close = df["close"]
    n = len(df)

    breakout = close > ind["donchian_high_break"]
    volume_ok = ind["vol_ratio"] > vol_mult
    raw_entry = (breakout & volume_ok).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    highest_since_entry = -np.inf

    close_vals = close.values
    donchian_low_exit_vals = ind["donchian_low_exit"].values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            highest_since_entry = max(highest_since_entry, close_vals[i])

            exit_signal = False

            # Salida por trailing Donchian de M barras
            if not math.isnan(donchian_low_exit_vals[i]) and close_vals[i] < donchian_low_exit_vals[i]:
                exit_signal = True

            # Salida por stop ATR desde el máximo alcanzado
            if not exit_signal and not math.isnan(atr_vals[i]):
                stop_level = highest_since_entry - atr_k * atr_vals[i]
                if close_vals[i] < stop_level:
                    exit_signal = True

            # Salida por tiempo
            if not exit_signal and (i - entry_idx) >= hold_max:
                exit_signal = True

            if exit_signal:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = -np.inf
        else:
            if raw_entry_vals[i]:
                # Señal detectada en la barra cerrada i; la entrada real ocurre
                # en la apertura de la barra siguiente (i+1), marcada aquí como
                # señal de entrada en i+1 para que el motor de backtest ejecute
                # en la siguiente barra.
                if i + 1 < n:
                    entries_arr[i + 1] = True

    # Sincronizamos el estado de posición con las entradas desplazadas:
    # recorremos de nuevo para asegurar consistencia entre entradas y salidas
    # cuando una entrada cae exactamente en la barra siguiente al cierre de una posición.
    in_position = False
    entry_idx = -1
    highest_since_entry = -np.inf
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            highest_since_entry = close_vals[i]
            final_entries[i] = True
            continue

        if in_position:
            highest_since_entry = max(highest_since_entry, close_vals[i])

            exit_signal = False

            if not math.isnan(donchian_low_exit_vals[i]) and close_vals[i] < donchian_low_exit_vals[i]:
                exit_signal = True

            if not exit_signal and not math.isnan(atr_vals[i]):
                stop_level = highest_since_entry - atr_k * atr_vals[i]
                if close_vals[i] < stop_level:
                    exit_signal = True

            if not exit_signal and (i - entry_idx) >= hold_max:
                exit_signal = True

            if exit_signal:
                final_exits[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = -np.inf

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)

    return entries, exits