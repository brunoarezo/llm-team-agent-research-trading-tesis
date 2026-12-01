import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 23, "int"),   # hora UTC (cierre de barra) a partir de la cual se busca la entrada del viernes
    "hora_limite": (10, 23, "int"),    # hora UTC tope del lunes para forzar el cierre de la posicion
    "mult_rango": (1.0, 5.0, "float"), # multiplo del ATR que no debe superar el rango ya recorrido el viernes
    "atr_n": (5, 30, "int"),           # numero de barras para el ATR de referencia
    "hold_bars": (1, 48, "int"),       # barras a mantener la posicion tras la reapertura del fin de semana
}


def indicators(df, hora_entrada, hora_limite, mult_rango, atr_n, hold_bars):
    # hora_entrada, hora_limite, mult_rango y hold_bars no se usan para calcular
    # estos valores continuos (se aplican como umbrales en generate_signals),
    # pero se declaran para respetar el contrato de parametros.
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # rango recorrido dentro de la sesion (dia calendario) hasta la barra actual,
    # unicamente con datos pasados y presentes (cummax/cummin dentro del grupo del dia)
    day_key = df.index.normalize()
    running_high = high.groupby(day_key).cummax()
    running_low = low.groupby(day_key).cummin()
    session_range = running_high - running_low

    weekday = pd.Series(df.index.weekday, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "session_range": session_range,
            "weekday": weekday,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_limite, mult_rango, atr_n, hold_bars):
    ind = indicators(df, hora_entrada, hora_limite, mult_rango, atr_n, hold_bars)

    weekday = ind["weekday"].to_numpy()
    hour = ind["hour"].to_numpy()
    atr = ind["atr"].to_numpy()
    session_range = ind["session_range"].to_numpy()
    dates = df.index.normalize().to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    reopen_seen = False
    bars_since_reopen = 0
    last_entry_date = None

    FRIDAY = 4
    MONDAY = 0

    for i in range(n):
        wd = weekday[i]
        hr = hour[i]

        if not in_position:
            if wd == FRIDAY and hr >= hora_entrada and dates[i] != last_entry_date:
                a = atr[i]
                if np.isnan(a) or a <= 0:
                    range_ok = True
                else:
                    range_ok = session_range[i] <= mult_rango * a

                if range_ok:
                    entries[i] = True
                    in_position = True
                    last_entry_date = dates[i]
                    reopen_seen = False
                    bars_since_reopen = 0
        else:
            if not reopen_seen:
                if wd != FRIDAY:
                    reopen_seen = True
                    bars_since_reopen = 0
            else:
                bars_since_reopen += 1

            if reopen_seen:
                hit_hold = bars_since_reopen >= hold_bars
                hit_monday_deadline = (wd == MONDAY) and (hr >= hora_limite)
                if hit_hold or hit_monday_deadline:
                    exits[i] = True
                    in_position = False
                    reopen_seen = False
                    bars_since_reopen = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits