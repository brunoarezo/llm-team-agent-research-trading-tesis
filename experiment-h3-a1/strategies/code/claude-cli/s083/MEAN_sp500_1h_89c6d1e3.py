import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_max": (1.0, 3.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
    "atr_period": (7, 28, "int"),
    "session_start_offset": (5, 10, "int"),
    "vol_window": (10, 40, "int"),
}


def _session_hour(index):
    return index.hour


def indicators(df, vol_max, stop_atr, atr_period, session_start_offset, vol_window):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    hours = pd.Series(_session_hour(df.index), index=df.index)

    # Hora de cierre de la sesión de contado (servidor): 21:00
    close_session_hour = 21
    # Hora de apertura de la sesión regular (servidor): usamos offset parametrizable
    # respecto al cierre de sesión, para permitir ajustar el desfase horario del
    # servidor/broker sin fijar un valor mágico. session_start_offset son horas
    # antes del cierre de sesión que marcan el inicio de la sesión regular.
    open_session_hour = (close_session_hour - session_start_offset) % 24

    is_session_close_bar = hours == close_session_hour
    is_session_open_bar = hours == open_session_hour

    # Open de la barra que abre la sesión regular, propagado hacia adelante
    # (solo con información ya conocida: ffill usa valores pasados)
    session_open_price = open_.where(is_session_open_bar).ffill()

    # Retorno de la sesión regular hasta la barra de cierre de sesión
    session_return = close - session_open_price

    # True range y ATR (Wilder simplificado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Volatilidad realizada de vol_window barras vs media de 200 barras
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_window, min_periods=vol_window).std()
    realized_vol_ma200 = realized_vol.rolling(200, min_periods=200).mean()
    vol_ratio = realized_vol / realized_vol_ma200

    out = pd.DataFrame(index=df.index)
    out["is_session_close_bar"] = is_session_close_bar
    out["is_session_open_bar"] = is_session_open_bar
    out["session_open_price"] = session_open_price
    out["session_return"] = session_return
    out["atr"] = atr
    out["realized_vol"] = realized_vol
    out["realized_vol_ma200"] = realized_vol_ma200
    out["vol_ratio"] = vol_ratio
    out["vol_max"] = vol_max
    out["stop_atr"] = stop_atr

    return out


def generate_signals(df, vol_max, stop_atr, atr_period, session_start_offset, vol_window):
    ind = indicators(
        df,
        vol_max=vol_max,
        stop_atr=stop_atr,
        atr_period=atr_period,
        session_start_offset=session_start_offset,
        vol_window=vol_window,
    )

    close = df["close"]

    weak_session = ind["session_return"] < 0
    regime_ok = ind["vol_ratio"] < vol_max

    entries = ind["is_session_close_bar"] & weak_session & regime_ok
    entries = entries.fillna(False)

    # Salida programada: la barra que cierra la sesión regular del día
    # siguiente (barra de apertura de sesión regular).
    scheduled_exit = ind["is_session_open_bar"].fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_close = np.nan
    atr_values = ind["atr"].values
    close_values = close.values
    entries_values = entries.values
    scheduled_exit_values = scheduled_exit.values

    for i in range(n):
        if in_position:
            current_atr = atr_values[i]
            stop_hit = False
            if not np.isnan(current_atr) and not np.isnan(entry_close):
                stop_level = entry_close - stop_atr * current_atr
                if close_values[i] <= stop_level:
                    stop_hit = True

            if stop_hit or scheduled_exit_values[i]:
                exits.iloc[i] = True
                in_position = False
                entry_close = np.nan
                # No reabrir en la misma barra en la que se sale, aunque
                # coincida con una señal de entrada.
                continue

        if not in_position and entries_values[i]:
            in_position = True
            entry_close = close_values[i]

    return entries, exits