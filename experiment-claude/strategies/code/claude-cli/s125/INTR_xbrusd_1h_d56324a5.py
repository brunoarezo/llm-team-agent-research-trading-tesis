import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 15, "int"),
    "lookback_bars": (3, 10, "int"),
    "ret_thr": (0.2, 2.0, "float"),
    "hold_bars": (2, 8, "int"),
    "atr_period": (7, 30, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, hora_entrada, lookback_bars, ret_thr, hold_bars, atr_period):
    atr = _atr(df, atr_period)

    # Retorno acumulado de las lookback_bars barras cerradas inmediatamente
    # anteriores a la barra actual (no incluye la barra actual).
    close_shifted = df["close"].shift(1)
    close_lookback_ago = df["close"].shift(1 + lookback_bars)
    cum_ret = close_shifted - close_lookback_ago

    # Normalizado en unidades de ATR (también calculado con datos ya cerrados).
    atr_shifted = atr.shift(1)
    cum_ret_atr = cum_ret / atr_shifted

    is_entry_hour = (df.index.hour == hora_entrada).astype(int)

    # Mínimo de las lookback_bars barras previas a la entrada (barras cerradas).
    rolling_min_prev = df["low"].shift(1).rolling(window=lookback_bars, min_periods=lookback_bars).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_ret"] = cum_ret
    out["cum_ret_atr"] = cum_ret_atr
    out["is_entry_hour"] = is_entry_hour
    out["rolling_min_prev"] = rolling_min_prev

    return out


def generate_signals(df, hora_entrada, lookback_bars, ret_thr, hold_bars, atr_period):
    ind = indicators(df, hora_entrada, lookback_bars, ret_thr, hold_bars, atr_period)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    weakness = ind["cum_ret_atr"] < -ret_thr
    entry_cond = (ind["is_entry_hour"] == 1) & weakness & ind["cum_ret_atr"].notna()

    entry_positions = np.flatnonzero(entry_cond.to_numpy())
    lows = df["low"].to_numpy()
    stop_levels = ind["rolling_min_prev"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    position_exit_deadline = -1
    stop_level = np.nan

    for i in range(n):
        if not in_position and entry_cond.iat[i]:
            # No abrir nueva entrada si ya está pendiente de gestión (evita solapes).
            entries_arr[i] = True
            in_position = True
            position_exit_deadline = i + hold_bars
            stop_level = stop_levels[i]
            continue

        if in_position:
            # Salida por stop: el precio (mínimo de la barra) cae por debajo
            # del mínimo de las lookback_bars barras previas a la entrada.
            hit_stop = lows[i] < stop_level if not np.isnan(stop_level) else False
            hit_time = i >= position_exit_deadline

            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                position_exit_deadline = -1
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits