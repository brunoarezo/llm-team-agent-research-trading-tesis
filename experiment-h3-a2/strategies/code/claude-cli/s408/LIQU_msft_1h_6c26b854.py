import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.002, 0.02, "float"),
    "pos_max": (0.1, 0.5, "float"),
    "rango_dias": (5, 60, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, umbral_debilidad, pos_max, rango_dias, hold_bars):
    idx = df.index
    dates = idx.normalize()

    # Agregados diarios construidos SOLO con barras ya cerradas de cada día.
    daily_open = df['open'].groupby(dates).first().sort_index()
    daily_close = df['close'].groupby(dates).last().sort_index()

    weekday = pd.Series(daily_close.index.weekday, index=daily_close.index)
    is_friday = weekday == 4

    # Retorno de la sesión del viernes, calculado con el open/close de ESE día.
    ret_viernes_daily = (daily_close / daily_open - 1.0).where(is_friday)

    # Posición del cierre del viernes dentro del rango de los últimos rango_dias
    # cierres diarios (incluye el propio día, que es lo que define "rango reciente").
    roll_min = daily_close.rolling(rango_dias, min_periods=rango_dias).min()
    roll_max = daily_close.rolling(rango_dias, min_periods=rango_dias).max()
    denom = (roll_max - roll_min).replace(0.0, np.nan)
    pos_daily = ((daily_close - roll_min) / denom).where(is_friday)

    close_ref_daily = daily_close.where(is_friday)

    # ¿El día de trading anterior fue viernes? (info puramente calendárica).
    prev_weekday = weekday.shift(1)
    prev_was_friday_daily = (prev_weekday == 4).fillna(False)

    # Claves para evitar look-ahead:
    # 1) Rellenamos hacia adelante el último valor "de viernes" conocido.
    # 2) Desplazamos UN día de trading completo, de modo que el valor del
    #    propio viernes solo se vuelve visible a partir del día de trading
    #    siguiente (lunes), nunca dentro de las barras del viernes mismo.
    ret_ff = ret_viernes_daily.ffill().shift(1)
    pos_ff = pos_daily.ffill().shift(1)
    close_ref_ff = close_ref_daily.ffill().shift(1)

    retorno_viernes = ret_ff.reindex(dates).to_numpy()
    pos_rango = pos_ff.reindex(dates).to_numpy()
    close_viernes_ref = close_ref_ff.reindex(dates).to_numpy()
    prev_day_was_friday = prev_was_friday_daily.reindex(dates).fillna(False).to_numpy().astype(float)

    dates_arr = dates.to_numpy()
    first_bar = np.empty(len(dates_arr), dtype=bool)
    first_bar[0] = True
    if len(dates_arr) > 1:
        first_bar[1:] = dates_arr[1:] != dates_arr[:-1]

    out = pd.DataFrame(
        {
            'retorno_viernes': retorno_viernes,
            'pos_rango': pos_rango,
            'close_viernes_ref': close_viernes_ref,
            'prev_day_was_friday': prev_day_was_friday,
            'is_first_bar_of_day': first_bar.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, umbral_debilidad, pos_max, rango_dias, hold_bars):
    ind = indicators(df, umbral_debilidad, pos_max, rango_dias, hold_bars)

    n = len(df)
    close = df['close'].to_numpy()
    first_bar = ind['is_first_bar_of_day'].to_numpy() > 0.5
    prev_friday = ind['prev_day_was_friday'].to_numpy() > 0.5
    ret_v = ind['retorno_viernes'].to_numpy()
    pos_v = ind['pos_rango'].to_numpy()
    ref_v = ind['close_viernes_ref'].to_numpy()

    cond = (
        first_bar
        & prev_friday
        & (ret_v < -umbral_debilidad)
        & (pos_v < pos_max)
        & (~np.isnan(ref_v))
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    ref_close = np.nan

    for i in range(n):
        if not in_position:
            if cond[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                ref_close = ref_v[i]
        else:
            bars_held = i - entry_idx
            if close[i] > ref_close or bars_held >= hold_bars:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s