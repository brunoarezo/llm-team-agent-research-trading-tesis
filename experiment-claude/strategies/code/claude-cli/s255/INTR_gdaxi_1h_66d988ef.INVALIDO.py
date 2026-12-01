import pandas as pd
import numpy as np
import math

# --- Parametros libres --------------------------------------------------
PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # dias para la ATR diaria (volatilidad de referencia)
    "gap_mult": (0.3, 2.0, "float"),# umbral de "hueco material" en unidades de ATR_d -> entradas
    "hold_bars": (1, 10, "int"),    # barras 1h en cartera antes de salida por tiempo -> salidas
    "stop_mult": (0.5, 3.0, "float"),# distancia del stop en unidades de ATR_d -> salidas
}

# Horas de sesion (CET), fijas por ser hechos de calendario del subyacente,
# no grados de libertad de la tesis: apertura del contado ~09:00, barra previa
# a la apertura ~08:00-09:00, cierre del contado ~17:30 -> ultima barra 1h
# completa antes de ese cierre es la de 17:00-18:00.
OPEN_HOUR = 9
PRE_OPEN_HOUR = 8
CASH_CLOSE_HOUR = 17


def indicators(df, atr_n, gap_mult, hold_bars, stop_mult):
    idx = df.index
    dates = idx.normalize()
    hours = idx.hour

    is_open_bar = pd.Series(hours == OPEN_HOUR, index=idx)
    is_pre_open_bar = pd.Series(hours == PRE_OPEN_HOUR, index=idx)
    is_close_bar = pd.Series(hours == CASH_CLOSE_HOUR, index=idx)

    # ATR diaria: media de los rangos (high-low) de los atr_n dias ANTERIORES.
    # El dia actual se excluye porque aun no ha cerrado en el momento de la
    # decision (apertura del contado), evitando lookahead intradia.
    daily_high = df['high'].groupby(dates).max()
    daily_low = df['low'].groupby(dates).min()
    daily_range = daily_high - daily_low
    atr_prev_daily = daily_range.shift(1).rolling(atr_n, min_periods=atr_n).mean()
    atr_d = pd.Series(dates.map(atr_prev_daily), index=idx, dtype=float)

    # C_pre: close de la barra 1h inmediatamente anterior a la apertura del
    # contado. Se propaga hacia adelante SOLO dentro del mismo dia (ffill por
    # grupo), de modo que las barras anteriores a que ocurra ese cierre
    # quedan en NaN (nunca se usa informacion aun no observada).
    c_pre = df['close'].where(is_pre_open_bar).groupby(dates).ffill()

    # C_cierre del dia previo: close de la ultima barra 1h antes del cierre
    # del contado. Es un dato del dia anterior, ya completo, por lo que es
    # valido para todas las barras del dia en curso.
    close_bar_close = df['close'].where(is_close_bar)
    c_cierre_por_dia = close_bar_close.groupby(dates).last()
    c_cierre_prev_por_dia = c_cierre_por_dia.shift(1)
    c_cierre_prev = pd.Series(dates.map(c_cierre_prev_por_dia), index=idx, dtype=float)

    hueco = np.log(c_pre) - np.log(c_cierre_prev)
    gap_threshold = -gap_mult * atr_d
    # nivel de referencia continuo del stop (usa la propia barra, solo a
    # efectos de exponer el calculo; generate_signals usa el minimo de la
    # barra de entrada real, que es path-dependent).
    stop_level_ref = df['low'] - stop_mult * atr_d

    out = pd.DataFrame(index=idx)
    out['atr_d'] = atr_d
    out['c_pre'] = c_pre
    out['c_cierre_prev'] = c_cierre_prev
    out['hueco'] = hueco
    out['gap_threshold'] = gap_threshold
    out['stop_level_ref'] = stop_level_ref
    out['is_open_bar'] = is_open_bar.astype(float)
    out['gap_bajista_material'] = (hueco < gap_threshold).astype(float)
    return out


def generate_signals(df, atr_n, gap_mult, hold_bars, stop_mult):
    ind = indicators(df, atr_n, gap_mult, hold_bars, stop_mult)

    n = len(df)
    close = df['close'].values
    open_ = df['open'].values
    low = df['low'].values

    hueco = ind['hueco'].values
    gap_threshold = ind['gap_threshold'].values
    is_open_bar = ind['is_open_bar'].values.astype(bool)
    atr_d = ind['atr_d'].values
    c_cierre_prev = ind['c_cierre_prev'].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    entry_low = np.nan
    entry_atr = np.nan
    entry_c_cierre = np.nan

    for i in range(n):
        if not in_position:
            if is_open_bar[i] and not np.isnan(gap_threshold[i]) and not np.isnan(hueco[i]):
                gap_bajista_material = hueco[i] < gap_threshold[i]
                confirmacion_absorcion = close[i] > open_[i]
                if gap_bajista_material and confirmacion_absorcion:
                    entries[i] = True
                    in_position = True
                    bars_in_trade = 0
                    entry_low = low[i]
                    entry_atr = atr_d[i]
                    entry_c_cierre = c_cierre_prev[i]
        else:
            bars_in_trade += 1

            hit_time = bars_in_trade >= hold_bars

            hit_gap_cerrado = (
                not np.isnan(entry_c_cierre) and close[i] >= entry_c_cierre
            )

            if not np.isnan(entry_atr):
                stop_level = entry_low - stop_mult * entry_atr
                hit_stop = close[i] < stop_level
            else:
                hit_stop = False

            if hit_time or hit_gap_cerrado or hit_stop:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                entry_atr = np.nan
                entry_c_cierre = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s