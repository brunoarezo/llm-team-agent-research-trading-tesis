import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "range_frac": (0.20, 0.45, "float"),
    "hold_max": (3, 20, "int"),
    "last_hour": (13, 15, "int"),
}


def _session_stats(df):
    """Estadisticos de la sesion regular calculados solo con informacion
    ya conocida hasta la barra actual (sin mirar barras futuras)."""
    date = df.index.normalize()
    day_open = df.groupby(date)["open"].transform("first")
    # acumulados dentro del dia: max/min conocidos hasta la barra actual
    day_high_running = df.groupby(date)["high"].cummax()
    day_low_running = df.groupby(date)["low"].cummin()
    return date, day_open, day_high_running, day_low_running


def indicators(df, atr_n, vol_mult, range_frac, hold_max, last_hour):
    atr_n = int(atr_n)
    hold_max = int(hold_max)
    last_hour = int(last_hour)

    date, day_open, day_high_running, day_low_running = _session_stats(df)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno de la sesion medido desde la apertura del dia hasta el cierre
    # de la barra actual (barra actual = ultima conocida, nunca futura).
    session_return = (close - day_open) / day_open

    # True range y ATR usando solo cierre previo (shift(1), no futuro).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(100, min_periods=20).median()
    vol_ratio = atr / atr_median

    # Posicion del cierre actual dentro del rango de la sesion conocido
    # hasta el momento (no usa el rango final del dia, solo el acumulado).
    day_range_running = (day_high_running - day_low_running).replace(0, np.nan)
    close_pos_in_range = (close - day_low_running) / day_range_running

    # Hora de la barra, para detectar "ultima barra de sesion" sin mirar
    # hacia adelante (umbral fijo de reloj, no depende de barras futuras).
    bar_hour = df.index.hour

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "vol_ratio": vol_ratio,
            "close_pos_in_range": close_pos_in_range,
            "bar_hour": bar_hour,
            "day_id": date.astype("int64"),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, vol_mult, range_frac, hold_max, last_hour):
    atr_n = int(atr_n)
    hold_max = int(hold_max)
    last_hour = int(last_hour)

    ind = indicators(df, atr_n, vol_mult, range_frac, hold_max, last_hour)

    # "Ultima barra de la sesion ya cerrada" identificada por umbral de hora
    # fijo (no requiere conocer la barra siguiente ni el dia completo).
    is_late_session_bar = ind["bar_hour"] >= last_hour

    weak_close = ind["session_return"] < 0
    regime_ok = ind["vol_ratio"] < vol_mult
    lower_third = ind["close_pos_in_range"] <= range_frac

    entry_condition = is_late_session_bar & weak_close & regime_ok & lower_third
    entry_condition = entry_condition.fillna(False)

    # Se decide con la barra actual ya cerrada; la ejecucion real (compra al
    # cierre) ocurre en la barra siguiente disponible para el motor de backtest,
    # por eso no se aplica ningun shift hacia adelante aqui: la entrada se marca
    # en la barra donde la informacion ya esta disponible.
    entries = entry_condition

    # Primera barra de la sesion siguiente: cambia el dia respecto a la barra
    # anterior. Usamos shift(1) (pasado), nunca shift(-1).
    day_id = ind["day_id"]
    is_first_bar_of_day = day_id != day_id.shift(1)
    is_first_bar_of_day.iloc[0] = False

    exit_by_gap_capture = is_first_bar_of_day & entries.shift(1).fillna(False)

    # Salida forzada por tiempo maximo en posicion: se calcula con una cuenta
    # de barras desde la ultima entrada, usando solo informacion pasada.
    bars_since_entry = pd.Series(np.nan, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_by_gap_capture.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if entries.iloc[i] and not in_position:
            in_position = True
            bars_held = 0

    return entries, exits