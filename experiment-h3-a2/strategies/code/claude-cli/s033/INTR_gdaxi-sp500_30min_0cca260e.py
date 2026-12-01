import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_hist": (10, 90, "int"),        # sesiones usadas para normalizar el hueco de apertura
    "umbral_gap": (0.5, 3.0, "float"),  # umbral del hueco normalizado (en desviaciones típicas)
    "umbral_us": (0.0, 0.02, "float"),  # umbral del retorno de la sesión de EEUU ya cerrada
    "frac_mecha": (0.1, 0.9, "float"),  # fracción mínima del rango de la 1ª barra recuperada desde el mínimo
    "stop_frac": (0.1, 1.5, "float"),   # distancia del stop bajo el mínimo de la 1ª barra (en rangos de esa barra)
}


def _build(df_a, df_b, n_hist, umbral_gap, umbral_us, frac_mecha, stop_frac):
    """
    Calcula todos los valores intermedios continuos usando exclusivamente
    información conocida en el momento de cada barra:
      - dentro de una sesión, solo se propaga hacia delante (ffill) lo ya
        ocurrido en barras anteriores de ese mismo día;
      - entre sesiones, solo se usan sesiones estrictamente anteriores
        (shift(1) sobre series diarias, merge_asof 'backward' sin match exacto).
    Nunca se usa una agregación sobre "todo el día de hoy" (p.ej. el cierre
    o la hora de la última barra de HOY) para decidir nada en barras de HOY:
    eso exigiría conocer barras futuras dentro de la propia sesión.
    """
    a = df_a.sort_index().copy()
    b = df_b.sort_index().copy()

    a_day = a.index.normalize()
    b_day = b.index.normalize()

    day_of_bar = pd.Series(a_day, index=a.index)

    bar_num = a.groupby(a_day).cumcount()          # causal: solo cuenta barras ya vistas
    is_first_bar = (bar_num == 0)

    # --- hueco de apertura: close de la 1ª barra de hoy vs. close de la barra inmediatamente
    #     anterior en la serie (que, en la 1ª barra del día, es la última barra de la sesión previa) ---
    prev_bar_close = a['close'].shift(1)
    gap_raw = np.log(a['close']) - np.log(prev_bar_close)

    gap_daily = gap_raw[is_first_bar]
    gap_daily.index = day_of_bar[is_first_bar].values   # una observación por sesión

    # desviación típica de los huecos de las n_hist sesiones ANTERIORES (excluye la de hoy)
    gap_std_daily = gap_daily.rolling(n_hist, min_periods=max(3, n_hist // 3)).std().shift(1)
    gap_z_daily = gap_daily / gap_std_daily.replace(0.0, np.nan)

    gap_z = day_of_bar.map(gap_z_daily)

    # --- OHLC de la 1ª barra de hoy, propagados SOLO hacia delante dentro del propio día ---
    first_low = a['low'].where(is_first_bar).groupby(a_day).ffill()
    first_high = a['high'].where(is_first_bar).groupby(a_day).ffill()
    first_close = a['close'].where(is_first_bar).groupby(a_day).ffill()
    first_range = first_high - first_low

    frac_mecha_val = (first_close - first_low) / first_range.replace(0.0, np.nan)

    prev_session_close = prev_bar_close.where(is_first_bar).groupby(a_day).ffill()

    # --- retorno de la última sesión de contado de EEUU YA CERRADA antes de la apertura europea de hoy ---
    b_daily_close = b.groupby(b_day)['close'].last()
    us_ret_daily = np.log(b_daily_close) - np.log(b_daily_close.shift(1))

    eu_days = pd.Series(sorted(pd.unique(a_day)))
    us_frame = pd.DataFrame({'d': us_ret_daily.index, 'r': us_ret_daily.values}).sort_values('d')
    eu_frame = pd.DataFrame({'d': eu_days.values})
    merged = pd.merge_asof(
        eu_frame, us_frame, on='d',
        direction='backward', allow_exact_matches=False,  # nunca el mismo día: solo sesiones ya cerradas
    )
    us_ret_by_day = pd.Series(merged['r'].values, index=merged['d'].values)
    us_ret_prior = day_of_bar.map(us_ret_by_day)

    # --- hora esperada de cierre de la sesión de hoy, estimada con la última barra de AYER
    #     (sesión ya completada), nunca con la de hoy ---
    tod = pd.Series(a.index.hour * 60 + a.index.minute, index=a.index)
    daily_last_tod = tod.groupby(a_day).max()
    expected_close_tod_daily = daily_last_tod.shift(1)
    expected_close_tod = day_of_bar.map(expected_close_tod_daily)

    out = pd.DataFrame(index=a.index)
    out['is_first_bar'] = is_first_bar
    out['gap_raw'] = gap_raw
    out['gap_z'] = gap_z
    out['frac_mecha_val'] = frac_mecha_val
    out['us_ret_prior'] = us_ret_prior
    out['prev_session_close'] = prev_session_close
    out['first_bar_low'] = first_low
    out['first_bar_range'] = first_range
    out['stop_level'] = first_low - stop_frac * first_range
    out['tod'] = tod
    out['expected_close_tod'] = expected_close_tod

    return out


def indicators(df_a, df_b, n_hist, umbral_gap, umbral_us, frac_mecha, stop_frac):
    return _build(df_a, df_b, n_hist, umbral_gap, umbral_us, frac_mecha, stop_frac)


def generate_signals(df_a, df_b, n_hist, umbral_gap, umbral_us, frac_mecha, stop_frac):
    a = df_a.sort_index()
    ind = _build(df_a, df_b, n_hist, umbral_gap, umbral_us, frac_mecha, stop_frac)

    is_first_bar = ind['is_first_bar']

    # (a) hueco bajista significativo, (b) sin causa en Wall Street, (c) ya absorbido en la 1ª barra
    cond_gap = ind['gap_z'] < -umbral_gap
    cond_us = ind['us_ret_prior'] > -umbral_us
    cond_absorcion = ind['frac_mecha_val'] > frac_mecha

    entradas_largo = (is_first_bar & cond_gap & cond_us & cond_absorcion).fillna(False).astype(bool)

    close = a['close']
    eod_exit = ind['tod'] >= ind['expected_close_tod']            # cierre de la sesión europea de hoy
    recovery_exit = close >= ind['prev_session_close']            # el hueco ya se ha cerrado del todo
    stop_exit = close <= ind['stop_level']                        # el hueco no era flujo, sino información

    salidas_largo = (eod_exit | recovery_exit | stop_exit)
    salidas_largo = salidas_largo & (~is_first_bar)   # nunca se sale en la misma barra en que se entra
    salidas_largo = salidas_largo.fillna(False).astype(bool)

    entradas_corto = pd.Series(False, index=a.index)  # la tesis solo opera el lado largo
    salidas_corto = pd.Series(False, index=a.index)

    entradas_largo = entradas_largo & (~entradas_corto)  # exclusividad reforzada por seguridad

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto