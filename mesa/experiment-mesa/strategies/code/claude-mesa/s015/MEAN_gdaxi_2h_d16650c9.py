import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_down": (2, 8, "int"),
    "n_up_exit": (1, 4, "int"),
    "hold_max": (4, 20, "int"),
}

_MIN_BROKER_HOUR = 10
_MAX_BROKER_HOUR = 18


def _consecutive_count(cond: pd.Series) -> pd.Series:
    """Cuenta causal de repeticiones consecutivas de True terminando en cada barra.

    No usa informacion futura: en cada posicion solo depende de valores
    pasados y presentes de `cond`.
    """
    cond = cond.fillna(False)
    reset_group = (~cond).cumsum()
    streak = cond.groupby(reset_group).cumsum()
    return streak.astype(float)


def indicators(df, n_down, n_up_exit, hold_max):
    close = df["close"]

    down_move = close.diff() < 0
    up_move = close.diff() > 0

    down_streak = _consecutive_count(down_move)
    up_streak = _consecutive_count(up_move)

    broker_hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "down_streak": down_streak,
            "up_streak": up_streak,
            "broker_hour": broker_hour,
        },
        index=df.index,
    )
    # n_up_exit y hold_max no transforman los indicadores continuos en si,
    # pero gobiernan la logica de salida en generate_signals (ver abajo).
    out.attrs["n_down"] = n_down
    out.attrs["n_up_exit"] = n_up_exit
    out.attrs["hold_max"] = hold_max
    return out


def generate_signals(df, n_down, n_up_exit, hold_max):
    close = df["close"]
    n = len(df)

    down_move = close.diff() < 0
    up_move = close.diff() > 0

    down_streak = _consecutive_count(down_move).to_numpy()
    up_streak = _consecutive_count(up_move).to_numpy()

    hours = df.index.hour.to_numpy()

    def is_broker_hour(idx):
        if idx < 0 or idx >= n:
            return False
        return _MIN_BROKER_HOUR <= hours[idx] <= _MAX_BROKER_HOUR

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    i = 0
    while i < n:
        if not in_position:
            # Senal evaluada con la barra t = i ya cerrada: al menos n_down
            # cierres consecutivos a la baja terminando en t, y t dentro del
            # horario de broker con Xetra abierto.
            if is_broker_hour(i) and down_streak[i] >= n_down:
                entry_candidate = i + 1
                if entry_candidate < n and is_broker_hour(entry_candidate):
                    entries[entry_candidate] = True
                    in_position = True
                    entry_idx = entry_candidate
                # si la barra t+1 no es horario de broker, la senal se
                # descarta: nunca se difiere la entrada.
        else:
            bars_since_entry = i - entry_idx
            # Solo cuentan barras posteriores a la entrada (i > entry_idx).
            up_exit_hit = (i > entry_idx) and (up_streak[i] >= n_up_exit)
            hold_hit = bars_since_entry >= hold_max

            if up_exit_hit or hold_hit:
                exit_open_idx = i + 1
                if exit_open_idx < n and hours[exit_open_idx] == 0:
                    # la barra de hora 0 no es operable: se usa la de 02:00
                    exit_open_idx += 1
                if exit_open_idx < n:
                    exits[exit_open_idx] = True
                in_position = False
                entry_idx = -1
        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s