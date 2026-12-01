import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (10, 18, "int"),
    "drop_pct": (0.02, 0.6, "float"),
    "hold_bars": (2, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

# Hora fija (UTC) de apertura de la sesión europea, usada como referencia
# para el retorno acumulado intradía. No es un parámetro libre: es un ancla
# calendario, no una variable de ajuste de señal.
_EUROPE_OPEN_HOUR = 7
_ATR_PERIOD = 14


def indicators(df, hora_entrada, drop_pct, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Precio de referencia: close de la barra de apertura europea de CADA día,
    # propagado hacia delante solo dentro del mismo día (ffill causal). Antes
    # de que esa barra exista en el día, el valor es NaN (no hay referencia).
    day_key = df.index.normalize()
    session_open_price = close.where(df.index.hour == _EUROPE_OPEN_HOUR)
    session_open_price = session_open_price.groupby(day_key).ffill()

    cum_return_pct = (close / session_open_price - 1.0) * 100.0

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    out = pd.DataFrame(index=df.index)
    out["session_open_price"] = session_open_price
    out["cum_return_pct"] = cum_return_pct
    out["atr"] = atr
    out["hour"] = df.index.hour.to_numpy()
    out["dayofweek"] = df.index.dayofweek.to_numpy()
    return out


def generate_signals(df, hora_entrada, drop_pct, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, drop_pct, hold_bars, stop_atr)

    hour_ok = df.index.hour == hora_entrada
    weekday_ok = df.index.dayofweek <= 3  # lunes(0) a jueves(3)
    drop_ok = (ind["cum_return_pct"] < -drop_pct).to_numpy()
    has_atr = (~ind["atr"].isna()).to_numpy()

    raw_entry = hour_ok & weekday_ok & drop_ok & has_atr

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr = ind["atr"].to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    stop_price = -np.inf

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = low[i] <= stop_price
            time_exit = bars_in_trade >= hold_bars
            if hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                stop_price = -np.inf
        else:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
                stop_price = close[i] - stop_atr * atr[i]

    # Si el libro de datos termina con una posición abierta, se cierra en la
    # última barra disponible para no dejar operaciones sin salida.
    if in_position:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits