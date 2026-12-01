import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "win": (20, 300, "int"),
    "z_in": (0.8, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "max_hold": (1, 10, "int"),
    "min_bars_left": (1, 3, "int"),
}

# Hora de cierre de la sesión regular de EE. UU. (16:00 ET). Esta hora es un
# hecho de calendario conocido de antemano, no un dato futuro de precios: se
# puede calcular en cualquier barra usando únicamente su propia marca de
# tiempo, sin mirar ninguna barra posterior.
_SESSION_CLOSE_HOUR = 16
_SESSION_CLOSE_MINUTE = 0


def _bars_left_in_session(index):
    # Minutos restantes hasta el cierre de sesión calculados a partir de la
    # marca de tiempo de la PROPIA barra (reloj, no datos). No depende de
    # cuántas barras existan realmente después en el DataFrame.
    close_minutes_of_day = _SESSION_CLOSE_HOUR * 60 + _SESSION_CLOSE_MINUTE
    cur_minutes_of_day = index.hour * 60 + index.minute
    minutes_left = close_minutes_of_day - cur_minutes_of_day
    bars_left = np.floor(minutes_left.values / 60.0).astype(int)
    bars_left = np.clip(bars_left, 0, None)
    return pd.Series(bars_left, index=index)


def _is_last_bar_session(index):
    # Última barra de la sesión = no queda ninguna barra horaria más antes
    # del cierre según el reloj. Puramente función de la propia marca de
    # tiempo de la barra, sin usar ninguna fila futura.
    bars_left = _bars_left_in_session(index)
    return bars_left <= 0


def _common_index(df_a, df_b):
    return df_a.index.intersection(df_b.index)


def indicators(df_a, df_b, win, z_in, z_out, z_stop, max_hold, min_bars_left):
    idx = _common_index(df_a, df_b)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(a)
    log_b = np.log(b)
    spread = log_a - log_b

    mean = spread.rolling(window=win, min_periods=win).mean()
    std = spread.rolling(window=win, min_periods=win).std(ddof=0)
    z = (spread - mean) / std.replace(0.0, np.nan)

    bars_left = _bars_left_in_session(idx)
    is_last_bar = _is_last_bar_session(idx)

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "z": z,
            "bars_left_in_session": bars_left,
            "is_last_bar_session": is_last_bar,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, win, z_in, z_out, z_stop, max_hold, min_bars_left):
    ind = indicators(df_a, df_b, win, z_in, z_out, z_stop, max_hold, min_bars_left)
    idx = ind.index

    z = ind["z"]
    bars_left = ind["bars_left_in_session"]
    is_last_bar = ind["is_last_bar_session"]

    valid = z.notna()

    can_open = valid & (~is_last_bar) & (bars_left >= min_bars_left)

    cheap = can_open & (z <= -z_in)   # spread barato -> largo spread
    expensive = can_open & (z >= z_in)  # spread caro -> corto spread

    entries_long = cheap & (~expensive)
    entries_short = expensive & (~cheap)

    # Salidas "de intención": convergencia, divergencia excesiva o cierre
    # obligatorio de sesión. El tope de tenencia (max_hold) lo aplica el
    # motor de backtest a nivel de posición; aquí emitimos la señal de
    # salida basada en información puramente contemporánea.
    converge = valid & (z.abs() <= z_out)
    blowup = valid & (z.abs() >= z_stop)
    forced_close = is_last_bar

    exits_long = converge | blowup | forced_close
    exits_short = converge | blowup | forced_close

    entries_long = entries_long.reindex(idx).fillna(False)
    exits_long = exits_long.reindex(idx).fillna(False)
    entries_short = entries_short.reindex(idx).fillna(False)
    exits_short = exits_short.reindex(idx).fillna(False)

    return entries_long, exits_long, entries_short, exits_short