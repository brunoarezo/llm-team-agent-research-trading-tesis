import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_dow": (3, 4, "int"),      # 3=jueves, 4=viernes
    "hold_bars": (1, 8, "int"),      # barras de 2h hasta la salida por tiempo
    "ma_len": (20, 400, "int"),      # longitud de la media de tendencia
    "atr_stop": (1.0, 5.0, "float"), # múltiplo de ATR(14) para el stop
}


def _atr14(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)  # información pasada, permitido
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(14).mean()


def indicators(df, entry_dow, hold_bars, ma_len, atr_stop):
    close = df["close"]
    ma = close.rolling(ma_len).mean()
    atr = _atr14(df)

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # "Última barra de 2h de la sesión" se define por el reloj de la sesión
    # (hora del propio timestamp de la barra), no por comparar con la barra
    # siguiente: el cierre de mercado (p.ej. 16:00 ET) es un dato de calendario
    # conocido de antemano, no información futura del precio.
    is_late_session_bar = (hour >= 14).astype(float)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "dow": dow.astype(float),
            "hour": hour.astype(float),
            "is_late_session_bar": is_late_session_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, hold_bars, ma_len, atr_stop):
    ind = indicators(df, entry_dow, hold_bars, ma_len, atr_stop)

    close = df["close"].to_numpy()
    ma = ind["ma"].to_numpy()
    atr = ind["atr"].to_numpy()
    dow = ind["dow"].to_numpy()
    hour = ind["hour"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_hit = False
            if not np.isnan(atr[i]):
                stop_level = entry_price - atr_stop * atr[i]
                stop_hit = close[i] <= stop_level
            if bars_held >= hold_bars or stop_hit:
                exits[i] = True
                in_position = False
        else:
            if (
                not np.isnan(ma[i])
                and not np.isnan(dow[i])
                and not np.isnan(hour[i])
                and int(round(dow[i])) == entry_dow
                and hour[i] >= 14
                and close[i] > ma[i]
            ):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits