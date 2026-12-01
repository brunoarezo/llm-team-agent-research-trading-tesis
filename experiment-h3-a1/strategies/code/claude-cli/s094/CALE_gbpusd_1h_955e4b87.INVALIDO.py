import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_hour": (10, 23, "int"),      # hora (0-23) que marca el cierre americano ya cerrado el viernes
    "ret_thresh": (0.0005, 0.01, "float"),  # retorno mínimo (en valor absoluto) para considerar el cierre del viernes "débil"
    "hold_bars": (5, 60, "int"),        # barras horarias que se mantiene la posición como máximo
    "tp_atr": (0.5, 5.0, "float"),      # múltiplo del ATR sobre el cierre de referencia del viernes para salida anticipada
    "atr_n": (5, 30, "int"),            # periodo del ATR
}


def _session_building_blocks(df, close_hour):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)   # Monday=0 ... Sunday=6
    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.normalize(), index=idx)

    # Apertura del día (primer "open" de cada fecha calendario). Causal: el primer
    # bar de un día se conoce en cuanto ocurre y aplica hacia adelante ese mismo día.
    day_open = df.groupby(date)["open"].transform("first")

    # Primer bar de cada día calendario (usa solo la barra anterior, no el futuro)
    day_first_flag = date.ne(date.shift(1))

    is_friday = dow.eq(4)
    is_monday = dow.eq(0)

    friday_session_ret = (df["close"] / day_open) - 1.0

    # Barra que representa el "cierre americano ya cerrado" del viernes: la primera
    # barra del viernes con hour >= close_hour. cumsum dentro del día es causal.
    reached_close_hour = is_friday & hour.ge(close_hour)
    reached_cum = reached_close_hour.groupby(date).cumsum()
    measure_flag = reached_close_hour & reached_cum.eq(1)

    return dow, hour, date, day_open, day_first_flag, is_monday, friday_session_ret, measure_flag


def indicators(df, close_hour, ret_thresh, hold_bars, tp_atr, atr_n):
    (dow, hour, date, day_open, day_first_flag, is_monday,
     friday_session_ret, measure_flag) = _session_building_blocks(df, close_hour)

    weak_close = friday_session_ret.lt(-ret_thresh)

    # Señal "cierre débil del viernes" conocida en la barra de medición, propagada
    # hacia adelante (ffill = solo pasado) hasta la siguiente medición.
    signal_at_measure = pd.Series(
        np.where(measure_flag, weak_close.astype(float), np.nan), index=df.index
    )
    pending_weak_signal = signal_at_measure.ffill().fillna(0.0)

    friday_close_at_measure = pd.Series(
        np.where(measure_flag, df["close"].values, np.nan), index=df.index
    )
    friday_close_ref = friday_close_at_measure.ffill()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    tp_level = friday_close_ref + tp_atr * atr

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["friday_session_ret"] = friday_session_ret
    out["pending_weak_signal"] = pending_weak_signal
    out["friday_close_ref"] = friday_close_ref
    out["atr"] = atr
    out["tp_level"] = tp_level
    return out


def generate_signals(df, close_hour, ret_thresh, hold_bars, tp_atr, atr_n):
    (dow, hour, date, day_open, day_first_flag, is_monday,
     friday_session_ret, measure_flag) = _session_building_blocks(df, close_hour)

    weak_close = friday_session_ret.lt(-ret_thresh)

    signal_at_measure = pd.Series(
        np.where(measure_flag, weak_close.astype(float), np.nan), index=df.index
    )
    pending_weak_signal = signal_at_measure.ffill().fillna(0.0).gt(0.5)

    friday_close_at_measure = pd.Series(
        np.where(measure_flag, df["close"].values, np.nan), index=df.index
    )
    friday_close_ref = friday_close_at_measure.ffill()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    tp_level = friday_close_ref + tp_atr * atr

    # Entrada: primer bar del lunes (primer día hábil de la semana) tras un
    # cierre débil del viernes previo.
    entries = (day_first_flag & is_monday & pending_weak_signal).fillna(False)

    entry_id = entries.astype(int).cumsum()
    in_trade = entry_id.gt(0)
    bars_since_entry = pd.Series(df.groupby(entry_id).cumcount(), index=df.index)

    time_exit = in_trade & bars_since_entry.ge(hold_bars)
    tp_hit = in_trade & bars_since_entry.ge(1) & df["close"].gt(tp_level)

    exits = (time_exit | tp_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits