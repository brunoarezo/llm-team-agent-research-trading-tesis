import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: provisión de liquidez a la caída de la última hora en días
# bajistas de QQQ (1h), buscando capturar el rebote de rebalanceo de cierre.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "umbral_dia":    (20.0, 200.0, "float"),   # % (en puntos, se divide /100) de caída intradía mínima
    "dias_previos":  (1, 10, "int"),            # sesiones previas para medir el retorno acumulado
    "limite_panico": (200.0, 1200.0, "float"),  # % máximo de caída acumulada permitida (evita cascadas)
    "hold_bars":     (1, 5, "int"),              # barras de 1h que se mantiene la posición
}


def _session_components(df):
    """Calcula, de forma causal, los componentes de día/sesión necesarios."""
    dates = pd.Series(df.index.normalize(), index=df.index)

    # Apertura del día: el primer 'open' observado ese día (ya conocido
    # desde la primera barra de la sesión, no usa información futura).
    day_open = df.groupby(dates)["open"].transform("first")

    # Barra anterior (ya cerrada) dentro de la misma sesión.
    prev_close = df["close"].shift(1)
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    prev_date = dates.shift(1)
    same_day_as_prev = (dates == prev_date)

    # Retorno del día en curso medido desde la apertura hasta el cierre
    # de la barra anterior ya cerrada.
    day_return_so_far = (prev_close - day_open) / day_open
    day_return_so_far = day_return_so_far.where(same_day_as_prev)

    # Posición del cierre de la barra anterior dentro de su propio rango.
    prev_range = (prev_high - prev_low)
    prev_close_pos = (prev_close - prev_low) / prev_range.replace(0, np.nan)
    prev_close_pos = prev_close_pos.where(same_day_as_prev)

    # Marca de "última barra horaria de la sesión regular" (la que cierra
    # con la subasta). Se usa una regla fija de calendario (hora de cierre
    # conocida de antemano), no un cálculo sobre datos futuros.
    bar_hour = pd.Series(df.index.hour, index=df.index)
    is_last_bar = (bar_hour == 15)

    # Serie diaria de cierres (una observación por sesión) para medir el
    # retorno acumulado de las últimas N sesiones ya cerradas.
    daily_close = df.groupby(dates)["close"].last()
    daily_close = daily_close.sort_index()

    return dates, day_open, day_return_so_far, prev_close_pos, is_last_bar, daily_close


def indicators(df, umbral_dia, dias_previos, limite_panico, hold_bars):
    dates, day_open, day_return_so_far, prev_close_pos, is_last_bar, daily_close = _session_components(df)

    # Retorno acumulado de las últimas `dias_previos` sesiones, evaluado
    # hasta el cierre de AYER (shift(1) sobre la serie diaria: nunca incluye
    # la sesión en curso).
    daily_cum_return = daily_close.pct_change(dias_previos)
    daily_cum_return_known = daily_cum_return.shift(1)

    trailing_cum_return = dates.map(daily_cum_return_known)

    out = pd.DataFrame(index=df.index)
    out["day_return_so_far"] = day_return_so_far
    out["prev_close_pos"] = prev_close_pos
    out["trailing_cum_return"] = trailing_cum_return
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, umbral_dia, dias_previos, limite_panico, hold_bars):
    ind = indicators(df, umbral_dia, dias_previos, limite_panico, hold_bars)

    umbral_frac = umbral_dia / 100.0
    panico_frac = limite_panico / 100.0

    cond_dia_bajista = ind["day_return_so_far"] < -umbral_frac
    cond_tercio_inferior = ind["prev_close_pos"] <= (1.0 / 3.0)
    cond_no_panico = ind["trailing_cum_return"] > -panico_frac
    cond_ultima_barra = ind["is_last_bar"] == 1.0

    entries = cond_ultima_barra & cond_dia_bajista & cond_tercio_inferior & cond_no_panico
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    return entries, exits