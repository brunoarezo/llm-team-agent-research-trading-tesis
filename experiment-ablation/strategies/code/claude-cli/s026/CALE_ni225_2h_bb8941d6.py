import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (6, 20, "int"),     # hora del día (según el índice) a partir de la cual se permite entrar el viernes
    "atr_len": (5, 30, "int"),        # longitud del ATR en barras
    "min_drop": (0.1, 2.5, "float"),  # caída mínima (en múltiplos de ATR) exigida para considerar debilidad real
    "hold_bars": (1, 10, "int"),      # barras después de la apertura del lunes a las que se cierra la posición
    "stop_atr": (0.5, 4.0, "float"),  # stop de protección, en múltiplos de ATR, bajo el precio de entrada
}


def indicators(df, entry_hour, atr_len, min_drop, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Apertura de cada sesión diaria: el primer 'open' del día, conocido desde la
    # primera barra de ese día en adelante (no usa información futura).
    day_open = df.groupby(df.index.date)["open"].transform("first")

    # True Range / ATR causales: solo usan la barra actual y anteriores.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Retorno acumulado de la sesión en curso hasta la barra actual.
    session_return_so_far = (close - day_open) / day_open

    # Caída de la sesión, expresada en múltiplos de ATR (positiva si el precio
    # cayó respecto a la apertura del día).
    drop_in_atr = (day_open - close) / atr

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "atr": atr,
            "session_return_so_far": session_return_so_far,
            "drop_in_atr": drop_in_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, atr_len, min_drop, hold_bars, stop_atr):
    ind = indicators(df, entry_hour, atr_len, min_drop, hold_bars, stop_atr)

    n = len(df)
    dow = df.index.dayofweek       # 0 = lunes, 4 = viernes
    hour = df.index.hour

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    day_open = ind["day_open"].to_numpy()
    atr = ind["atr"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_price = 0.0
    monday_open_seen = False
    hold_count = 0

    for i in range(n):
        if in_position:
            # Detecta la apertura de la sesión del lunes (primera barra con
            # dow == lunes desde que se abrió la posición) y cuenta barras
            # transcurridas desde ahí.
            if dow[i] == 0 and not monday_open_seen:
                monday_open_seen = True
                hold_count = 0
            elif monday_open_seen:
                hold_count += 1

            hit_stop = low[i] <= stop_price
            hit_time = monday_open_seen and hold_count >= hold_bars

            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                monday_open_seen = False
                hold_count = 0
            continue

        # Sin posición abierta: buscar entrada el viernes, tarde en la sesión,
        # solo si ya hubo una caída real medida contra el ATR.
        if dow[i] == 4 and hour[i] >= entry_hour:
            a = atr[i]
            o = day_open[i]
            if not np.isnan(a) and not np.isnan(o) and a > 0:
                drop = o - close[i]
                if drop > min_drop * a:
                    entries[i] = True
                    in_position = True
                    stop_price = close[i] - stop_atr * a
                    monday_open_seen = False
                    hold_count = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits