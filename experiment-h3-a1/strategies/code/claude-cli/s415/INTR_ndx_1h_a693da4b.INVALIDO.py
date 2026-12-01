import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bar_index": (2, 6, "int"),
    "min_move": (0.1, 1.5, "float"),
    "atr_bars": (10, 60, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_date(df):
    return pd.Series(df.index, index=df.index).dt.normalize()


def indicators(df, bar_index, min_move, atr_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    session_date = _session_date(df)

    # Posición de la barra dentro de la sesión (1 = apertura de sesión)
    bar_num_in_session = session_date.groupby(session_date).cumcount() + 1
    bar_num_in_session.index = df.index

    # Apertura de la sesión (primera barra del día), propagada hacia adelante
    session_open = open_.groupby(session_date.values).transform("first")

    # Movimiento acumulado desde la apertura de la sesión hasta el cierre de la barra actual
    move_from_open = close - session_open

    # ATR clásico sobre barras ya cerradas (incluye la barra actual, que ya está cerrada
    # en el momento de evaluar la señal)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_bars, min_periods=atr_bars).mean()

    # Media de volumen de tics de las últimas atr_bars barras COMPLETAS (sin incluir
    # la barra actual) para comparar contra el volumen de la barra actual
    vol_mean_prev = volume.rolling(atr_bars, min_periods=atr_bars).mean().shift(1)

    # Posición del cierre dentro del rango de su propia barra (0 = mínimo, 1 = máximo)
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range
    close_position = close_position.fillna(0.0)

    out = pd.DataFrame(
        {
            "bar_num_in_session": bar_num_in_session,
            "session_open": session_open,
            "move_from_open": move_from_open,
            "atr": atr,
            "volume": volume,
            "vol_mean_prev": vol_mean_prev,
            "close_position": close_position,
            "low": low,
            "high": high,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, bar_index, min_move, atr_bars, stop_atr):
    ind = indicators(df, bar_index, min_move, atr_bars, stop_atr)

    bar_num = ind["bar_num_in_session"]
    move_from_open = ind["move_from_open"]
    atr = ind["atr"]
    volume = ind["volume"]
    vol_mean_prev = ind["vol_mean_prev"]
    close_position = ind["close_position"]
    close = ind["close"]
    low = ind["low"]

    valid = atr.notna() & vol_mean_prev.notna()

    is_target_bar = bar_num == bar_index
    move_ok = (move_from_open > 0) & (move_from_open > (min_move * atr))
    vol_expanding = volume > vol_mean_prev
    close_strong = close_position > (2.0 / 3.0)

    signal = valid & is_target_bar & move_ok & vol_expanding & close_strong

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    stop_level = -np.inf

    bar_num_vals = bar_num.values
    close_vals = close.values
    low_vals = low.values
    atr_vals = atr.values
    signal_vals = signal.values

    for i in range(n):
        if in_position:
            # Fin de sesión: salir en la apertura de la primera barra de la sesión siguiente
            if bar_num_vals[i] == 1:
                exits.iloc[i] = True
                in_position = False
            # Stop de invalidación: el cierre cae por debajo del mínimo de la barra de
            # señal menos un margen ajustable por ATR
            elif close_vals[i] < stop_level:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            a = atr_vals[i]
            a = 0.0 if np.isnan(a) else a
            stop_level = low_vals[i] - stop_atr * a

    return entries, exits