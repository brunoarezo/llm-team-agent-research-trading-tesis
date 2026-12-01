import pandas as pd
import numpy as np

# --- Constantes de calendario (no derivadas de los datos, por lo tanto no
# constituyen informacion futura): sesion de contado del Nasdaq = 6.5 horas
# a partir de la apertura (14:30 hora del feed) => 13 barras de 30min
# (posiciones 0..12 dentro de cada sesion). Es un hecho estructural del
# mercado, no una estadistica calculada sobre el propio dataframe.
_SESSION_BARS = 13
_LAST_BAR_POS = _SESSION_BARS - 1
_ATR_PERIOD = 20

PARAM_SPACE = {
    "or_bars": (1, 8, "int"),          # nº de barras de 30min que forman el rango de apertura
    "max_rango_atr": (0.5, 4.0, "float"),  # amplitud maxima del rango vs ATR20
    "n_ultimas": (1, 8, "int"),        # barras finales de sesion en las que no se permite entrar
    "max_hold": (2, 20, "int"),        # barras maximas en posicion
}


def _session_day(df):
    # Etiqueta de sesion (fecha calendario). No usa nada del futuro: solo
    # transforma el propio timestamp de la barra.
    return pd.Series(df.index.normalize(), index=df.index)


def _bar_position(day):
    # Posicion (0-indexada) de la barra dentro de su sesion, contando solo
    # barras ya vistas (orden cronologico) -> estrictamente causal.
    return day.groupby(day).cumcount()


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def _opening_range(df, day, pos, or_bars):
    # Maximo/minimo acumulado dentro de cada sesion (cummax/cummin): en la
    # barra t solo usa barras <= t de la misma sesion, nunca del futuro.
    cummax_high = df.groupby(day)["high"].cummax()
    cummin_low = df.groupby(day)["low"].cummin()

    # El rango "se cierra" (queda fijado) en la barra de posicion or_bars-1.
    # Se marca ese valor solo en esa barra y se propaga hacia adelante
    # (ffill) dentro de la misma sesion: para barras posteriores usa un
    # valor ya conocido, para barras anteriores queda en NaN (rango aun no
    # formado). No hay relleno hacia atras ni uso de estadisticos globales.
    or_high_at_close = cummax_high.where(pos == (or_bars - 1))
    or_low_at_close = cummin_low.where(pos == (or_bars - 1))

    or_high = or_high_at_close.groupby(day).ffill()
    or_low = or_low_at_close.groupby(day).ffill()
    return or_high, or_low


def indicators(df, or_bars, max_rango_atr, n_ultimas, max_hold):
    day = _session_day(df)
    pos = _bar_position(day)
    atr = _atr(df, _ATR_PERIOD)
    or_high, or_low = _opening_range(df, day, pos, or_bars)
    or_width = or_high - or_low

    entry_deadline_pos = _SESSION_BARS - 1 - n_ultimas

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = pos.astype(float)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_width"] = or_width
    out["atr"] = atr
    out["max_rango_atr_thresh"] = max_rango_atr * atr
    out["entry_deadline_pos"] = float(entry_deadline_pos)
    out["session_close_pos"] = float(_LAST_BAR_POS)
    return out


def generate_signals(df, or_bars, max_rango_atr, n_ultimas, max_hold):
    day = _session_day(df)
    pos = _bar_position(day)
    atr = _atr(df, _ATR_PERIOD)
    or_high, or_low = _opening_range(df, day, pos, or_bars)

    entry_deadline_pos = _SESSION_BARS - 1 - n_ultimas

    n = len(df)
    close = df["close"].to_numpy()
    day_arr = day.to_numpy()
    pos_arr = pos.to_numpy()
    or_high_arr = or_high.to_numpy()
    or_low_arr = or_low.to_numpy()
    atr_arr = atr.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entered_today = False
    entry_i = -1
    entry_or_low = np.nan
    prev_day = None

    for i in range(n):
        d = day_arr[i]

        if prev_day is not None and d != prev_day:
            # Nueva sesion: se libera el "ya operado hoy". Si por alguna
            # irregularidad (sesion mas corta que la asumida) quedara una
            # posicion abierta, se cierra en la primera barra de la nueva
            # sesion (usa solo la barra actual y la anterior, nada futuro).
            entered_today = False
            if in_pos:
                exits[i] = True
                in_pos = False
        prev_day = d

        if in_pos and i > entry_i:
            stop_hit = close[i] < entry_or_low
            session_close = pos_arr[i] >= _LAST_BAR_POS
            hold_exceeded = (i - entry_i) >= max_hold
            if stop_hit or session_close or hold_exceeded:
                exits[i] = True
                in_pos = False

        if (not in_pos) and (not entered_today):
            oh = or_high_arr[i]
            ol = or_low_arr[i]
            a = atr_arr[i]
            if (
                not np.isnan(oh)
                and not np.isnan(ol)
                and not np.isnan(a)
                and pos_arr[i] >= or_bars
                and pos_arr[i] <= entry_deadline_pos
            ):
                if close[i] > oh and (oh - ol) < max_rango_atr * a:
                    entries[i] = True
                    in_pos = True
                    entered_today = True
                    entry_i = i
                    entry_or_low = ol

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits