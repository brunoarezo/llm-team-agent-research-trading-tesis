import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buf_atr": (0.05, 0.6, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 40, "int"),
    "floor_atr": (0.05, 0.3, "float"),
}


def _session_atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, buf_atr, stop_atr, atr_n, floor_atr):
    hour = df.index.hour

    close = df["close"]
    open_ = df["open"]

    atr = _session_atr(df, atr_n)
    atr_prev = atr.shift(1)

    # Barra O: hour == 16, cierra al alza
    is_open_block = pd.Series(hour == 16, index=df.index)
    open_block_bullish = (close > open_) & is_open_block

    # close(O) propagado hacia adelante dentro de la sesion, solo conocido
    # desde que ocurre la barra O (sin usar futuro)
    close_O_raw = close.where(is_open_block)
    close_O = close_O_raw.ffill()
    open_block_bullish_flag = open_block_bullish.where(is_open_block).ffill().fillna(False).astype(bool)

    # colchon con piso minimo
    cushion = np.maximum(buf_atr, floor_atr) * atr_prev
    level_to_beat = close_O + cushion

    is_decision_bar = pd.Series(hour == 18, index=df.index)
    is_exit_bar = pd.Series(hour == 20, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["close_O"] = close_O
    out["open_block_bullish"] = open_block_bullish_flag
    out["cushion"] = cushion
    out["level_to_beat"] = level_to_beat
    out["close"] = close
    out["is_decision_bar"] = is_decision_bar
    out["is_exit_bar"] = is_exit_bar
    out["breakout_margin"] = close - level_to_beat

    return out


def generate_signals(df, buf_atr, stop_atr, atr_n, floor_atr):
    ind = indicators(df, buf_atr, stop_atr, atr_n, floor_atr)

    hour = df.index.hour
    close = df["close"]
    session_date = df.index.normalize()

    is_decision_bar = pd.Series(hour == 18, index=df.index)
    is_exit_bar = pd.Series(hour == 20, index=df.index)

    atr_prev = ind["atr_prev"]
    close_O = ind["close_O"]
    open_block_bullish = ind["open_block_bullish"]
    level_to_beat = ind["level_to_beat"]

    cond_entry_bar = (
        is_decision_bar
        & open_block_bullish
        & close_O.notna()
        & atr_prev.notna()
        & (close > level_to_beat)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    atr_prev_vals = atr_prev.to_numpy()
    is_exit_bar_vals = is_exit_bar.to_numpy()
    cond_entry_bar_vals = cond_entry_bar.to_numpy()
    session_date_vals = session_date.to_numpy()
    stop_atr_val = stop_atr

    in_position = False
    entry_price = np.nan
    entry_session = None
    stop_level = np.nan

    for i in range(n):
        cur_session = session_date_vals[i]

        if in_position:
            # salida anticipada por stop (comprobada en cada barra posterior a la entrada)
            if close_vals[i] <= stop_level:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                entry_session = None
                continue

            # salida fija en el cierre de hour=20 de la misma sesion
            if is_exit_bar_vals[i] and cur_session == entry_session:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                entry_session = None
                continue

        if (not in_position) and cond_entry_bar_vals[i]:
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_session = cur_session
            stop_level = entry_price - stop_atr_val * atr_prev_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits