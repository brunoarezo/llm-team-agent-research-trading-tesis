import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "open_bars": (1, 4, "int"),
    "ret_threshold_sd": (0.0, 1.5, "float"),
    "hold_bars": (1, 5, "int"),
    "vol_window": (10, 80, "int"),
}

# Regular trading session (NYSE/Nasdaq), fixed and known in advance -> no lookahead.
_SESSION_OPEN_MIN = 9 * 60 + 30   # 09:30
_SESSION_CLOSE_MIN = 16 * 60      # 16:00
_BAR_MINUTES = 30
_BARS_PER_DAY = (_SESSION_CLOSE_MIN - _SESSION_OPEN_MIN) // _BAR_MINUTES  # 13


def _bar_idx_in_day(index):
    """Posición de la barra dentro de la sesión, derivada únicamente de su
    propio timestamp y de un horario de sesión fijo conocido de antemano.
    No depende de cuántas barras tenga el día en los datos (eso sería mirar
    al futuro); depende solo del reloj."""
    minutes = index.hour * 60 + index.minute
    idx = (minutes - _SESSION_OPEN_MIN) // _BAR_MINUTES
    return idx.astype(int)


def indicators(df, open_bars, ret_threshold_sd, hold_bars, vol_window):
    idx = df.index
    date = idx.date
    bar_idx = pd.Series(_bar_idx_in_day(idx), index=idx)

    day = pd.Series(date, index=idx)
    close = df["close"]
    open_ = df["open"]

    # Apertura de la sesión de cada día: open de la primera barra de ese día.
    # first_open se "congela" en la primera barra y se arrastra hacia
    # adelante (ffill), nunca hacia atrás -> causal.
    is_first_bar = bar_idx.eq(0)
    day_open_raw = open_.where(is_first_bar)
    day_open = day_open_raw.groupby(day).ffill()

    # Retorno del primer tramo (open_bars barras), disponible recién cuando
    # se cierra la barra open_bars-1 de cada día; se arrastra hacia adelante
    # dentro del mismo día (ffill), nunca se usa información futura.
    morning_mark = bar_idx.eq(open_bars - 1)
    morning_ret_raw = (close / day_open - 1.0).where(morning_mark)
    morning_ret = morning_ret_raw.groupby(day).ffill()

    # Serie diaria de retorno de apertura, un valor por día (el fijado en la
    # barra open_bars-1). Se usa para la normalización por volatilidad.
    daily_morning = morning_ret_raw.dropna()
    daily_morning = daily_morning.groupby(day[daily_morning.index]).first()

    # Desviación del retorno de apertura en las vol_window sesiones
    # PREVIAS (shift(1) excluye el día actual -> nunca usa su propio valor
    # ni nada posterior).
    daily_sd = daily_morning.rolling(vol_window, min_periods=vol_window).std()
    daily_sd_prev = daily_sd.shift(1)

    # Se mapea la sd diaria (calculada solo con días anteriores) a cada
    # barra de ese día.
    sd_by_day = day.map(daily_sd_prev)
    morning_ret_norm = morning_ret / sd_by_day.replace(0.0, np.nan)

    bars_remaining = (_BARS_PER_DAY - 1) - bar_idx

    out = pd.DataFrame(
        {
            "bar_idx_in_day": bar_idx,
            "bars_remaining_in_day": bars_remaining,
            "day_open": day_open,
            "morning_ret": morning_ret,
            "morning_ret_norm": morning_ret_norm,
        },
        index=idx,
    )
    return out


def generate_signals(df, open_bars, ret_threshold_sd, hold_bars, vol_window):
    ind = indicators(df, open_bars, ret_threshold_sd, hold_bars, vol_window)

    bar_idx = ind["bar_idx_in_day"]
    morning_ret_norm = ind["morning_ret_norm"]

    entry_bar = _BARS_PER_DAY - 1 - hold_bars
    last_bar = _BARS_PER_DAY - 1

    valid = entry_bar >= open_bars  # evita solaparse con el tramo de apertura

    entries = (
        bar_idx.eq(entry_bar)
        & morning_ret_norm.gt(ret_threshold_sd)
        & morning_ret_norm.notna()
        & valid
    ).fillna(False)

    exits = bar_idx.eq(last_bar).fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits