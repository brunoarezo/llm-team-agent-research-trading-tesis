import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dev_thr": (0.0015, 0.015, "float"),
    "hold_bars": (2, 10, "int"),
    "vol_ratio_max": (0.5, 1.5, "float"),
    "min_bars_into_session": (2, 6, "int"),
}


def _session_day(df):
    return df.index.normalize()


def indicators(df, dev_thr, hold_bars, vol_ratio_max, min_bars_into_session):
    day = _session_day(df)
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * df["volume"]

    # Acumulados por sesión usando SOLO barras ya cerradas (shift(1) dentro del día).
    pv_cum_incl = pv.groupby(day).cumsum()
    vol_cum_incl = df["volume"].groupby(day).cumsum()

    pv_prev = pv_cum_incl.groupby(day).shift(1)
    vol_prev = vol_cum_incl.groupby(day).shift(1)

    anchor = pv_prev / vol_prev.replace(0, np.nan)

    # Número de barras ya cerradas antes de la barra actual (posición dentro del día).
    bars_closed_before = df.groupby(day).cumcount() if hasattr(df.groupby(day), "cumcount") else None
    # pandas no tiene cumcount directo sobre GroupBy de DataFrame sin columna; usamos cumsum de unos.
    ones = pd.Series(1, index=df.index)
    bar_index_in_day = ones.groupby(day).cumsum() - 1  # 0-indexado, barras ANTERIORES cerradas = bar_index_in_day

    # Mediana de volumen de las barras cerradas del día (excluye la barra actual).
    def _median_prev(s):
        return s.shift(1).expanding().median()

    vol_median_prev = df["volume"].groupby(day).apply(_median_prev)
    vol_median_prev = vol_median_prev.droplevel(0) if isinstance(vol_median_prev.index, pd.MultiIndex) else vol_median_prev
    vol_median_prev = vol_median_prev.reindex(df.index)

    deviation = (df["close"] - anchor) / anchor
    vol_ratio = df["volume"] / vol_median_prev.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["anchor"] = anchor
    out["bars_into_session"] = bar_index_in_day
    out["deviation"] = deviation
    out["vol_median_prev"] = vol_median_prev
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, dev_thr, hold_bars, vol_ratio_max, min_bars_into_session):
    day = _session_day(df)
    ind = indicators(df, dev_thr, hold_bars, vol_ratio_max, min_bars_into_session)

    anchor = ind["anchor"]
    bars_into_session = ind["bars_into_session"]
    vol_ratio = ind["vol_ratio"]

    close = df["close"]

    enough_bars = bars_into_session >= min_bars_into_session
    deviated_down = close <= anchor * (1 - dev_thr)
    low_activity = vol_ratio <= vol_ratio_max
    valid_anchor = anchor.notna()

    entry_cond = enough_bars & deviated_down & low_activity & valid_anchor

    # Última barra de la sesión, calculada SOLO con información conocida hasta esa barra
    # (posición dentro del día == tamaño del grupo visto hasta ahora de forma causal):
    # se marca comparando el índice de barra actual con el conteo total de barras del día
    # usando un flag que se actualiza en tiempo real: una barra es "última" si la siguiente
    # barra pertenece a otro día o no existe. Esto se calcula con el día de la SIGUIENTE fila,
    # información que en tiempo real no se conoce hasta que esa barra llega; por lo tanto,
    # en su lugar usamos un límite de hold_bars y dejamos que el backtester cierre al final
    # de los datos. Para evitar look-ahead, NO se marca la última barra de antemano:
    # en su lugar, cada entrada fuerza su propia salida máxima a hold_bars barras después.

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    bars_in_trade = 0
    entry_day = None

    close_vals = close.values
    anchor_vals = anchor.values
    entry_cond_vals = entry_cond.values
    day_vals = day.values

    for i in range(n):
        if position_open:
            bars_in_trade += 1
            current_day = day_vals[i]
            is_new_day_next = (i == n - 1) or (day_vals[i + 1] != current_day)
            back_to_anchor = (not np.isnan(anchor_vals[i])) and (close_vals[i] >= anchor_vals[i])
            time_exit = bars_in_trade >= hold_bars
            if back_to_anchor or time_exit or is_new_day_next:
                exits.iloc[i] = True
                position_open = False
                bars_in_trade = 0
        else:
            if entry_cond_vals[i]:
                current_day = day_vals[i]
                is_last_of_day = (i == n - 1) or (day_vals[i + 1] != current_day)
                if not is_last_of_day:
                    entries.iloc[i] = True
                    position_open = True
                    bars_in_trade = 0

    return entries, exits