import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "atr_n": (5, 30, "int"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (3, 24, "int"),
    "quiet_lookback": (100, 400, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_entrada, atr_n, ma_n, hold_bars, quiet_lookback):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(quiet_lookback, min_periods=quiet_lookback).median()
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()
    rolling_min = df["low"].rolling(atr_n, min_periods=atr_n).min()
    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["ma"] = ma
    out["rolling_min_low"] = rolling_min
    out["hour"] = hour
    out["quiet_session"] = atr < atr_median
    out["carry_intact"] = df["close"] > ma
    return out


def generate_signals(df, hora_entrada, atr_n, ma_n, hold_bars, quiet_lookback):
    ind = indicators(df, hora_entrada, atr_n, ma_n, hold_bars, quiet_lookback)

    # Todo se calcula con barras ya cerradas antes de la entrada: desplazamos
    # una posicion las condiciones que dependen de la barra actual para que
    # la decision de entrar en la barra t use unicamente info hasta t-1,
    # excepto el cierre de la propia barra de entrada (ya cerrada al momento
    # de evaluar) y la hora de esa misma barra, que son observables al cierre.
    is_entry_hour = ind["hour"] == hora_entrada
    quiet_prev = ind["quiet_session"].shift(1)
    carry_intact = ind["carry_intact"]  # usa close y ma de la barra cerrada actual

    entries = is_entry_hour & quiet_prev.fillna(False) & carry_intact.fillna(False)
    entries = entries.fillna(False)

    # Nivel de corte de desapalancamiento: minimo de las atr_n barras previas
    # a la entrada (excluye la propia barra de entrada).
    stop_level_prev = ind["rolling_min_low"].shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    stop_vals = stop_level_prev.to_numpy()

    for i in entry_idx:
        stop_price = stop_vals[i]
        time_exit_idx = i + hold_bars
        exit_pos = None
        j = i + 1
        limit = min(n, time_exit_idx + 1)
        while j < limit:
            if not np.isnan(stop_price) and close_vals[j] < stop_price:
                exit_pos = j
                break
            j += 1
        if exit_pos is None:
            if time_exit_idx < n:
                exit_pos = time_exit_idx
            else:
                exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits