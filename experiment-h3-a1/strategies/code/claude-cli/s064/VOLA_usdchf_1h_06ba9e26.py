import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_ref": (20, 100, "int"),
    "ratio_umbral": (0.3, 0.9, "float"),
    "hold_bars": (5, 60, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=n_atr, min_periods=n_atr).mean()


def indicators(df, n_atr, n_ref, ratio_umbral, hold_bars):
    atr = _atr(df, n_atr)
    atr_ref = atr.rolling(window=n_ref, min_periods=n_ref).mean()
    atr_ratio = atr / atr_ref

    close_shifted = df["close"].shift(n_atr)
    momentum_ok = (df["close"] > close_shifted).astype(float)

    low_prev_min = df["low"].shift(1).rolling(window=n_atr, min_periods=n_atr).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["atr_ratio"] = atr_ratio
    out["momentum_ok"] = momentum_ok
    out["low_prev_min"] = low_prev_min
    return out


def generate_signals(df, n_atr, n_ref, ratio_umbral, hold_bars):
    ind = indicators(df, n_atr, n_ref, ratio_umbral, hold_bars)

    contraction = ind["atr_ratio"] < ratio_umbral
    momentum_ok = ind["momentum_ok"] > 0.5
    signal_raw = contraction & momentum_ok

    # Entrar en la barra siguiente a la señal (evita usar el cierre de la
    # barra actual como si estuviera disponible al abrir la operación).
    entries = signal_raw.shift(1).fillna(False).astype(bool)

    # Nivel de corte: mínimo previo a la barra de señal, fijado en el
    # momento de la entrada y mantenido constante durante el hold.
    stop_level = ind["low_prev_min"].shift(1)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    stop_arr = stop_level.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    current_stop = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = (not np.isnan(current_stop)) and (close_arr[i] < current_stop)
            time_hit = bars_in_trade >= hold_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                current_stop = np.nan
        elif entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            current_stop = stop_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits