import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_retorno": (0.005, 0.05, "float"),
    "factor_vol": (1.0, 3.0, "float"),
    "n_semanas": (4, 26, "int"),
    "hold_bars": (1, 12, "int"),
}


def _weekly_features(df, n_semanas):
    """Calcula, de forma causal (sin usar barras futuras), la serie de
    retorno semanal, el ATR medio de la semana en curso (hasta la barra
    previa) y el ATR medio historico de las n_semanas semanas anteriores
    ya completadas."""
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]

    weekday = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # El maximo de hora visto hasta la barra actual (incluida) identifica,
    # de forma causal, cual es la ultima hora de sesion del dia una vez
    # que se ha observado al menos una vez en el historial. Solo usa datos
    # de la barra actual y anteriores (expanding), nunca futuros.
    running_max_hour = hour.expanding().max()
    is_last_bar_of_day = hour == running_max_hour
    is_last_bar_of_week = is_last_bar_of_day & (weekday == 4)

    # Identificador de semana ISO, atributo propio de cada barra (no
    # requiere mirar otras filas).
    iso = idx.isocalendar()
    week_id = pd.Series((iso["year"].astype(int) * 100 + iso["week"].astype(int)).values, index=idx)

    # True range causal (solo barra actual y la anterior).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media expandida del TR dentro de cada semana, incluyendo la barra
    # actual (solo usa filas <= t dentro del mismo grupo semanal: causal).
    grp = tr.groupby(week_id)
    expanding_mean_incl_current = grp.cumsum() / (grp.cumcount() + 1)

    # ATR medio de la semana "hasta la barra previa" (excluye la barra
    # actual, tal como pide el enunciado para el filtro).
    weekly_atr_so_far = expanding_mean_incl_current.shift(1)

    # Cierre del viernes de cada semana (barra de cierre semanal), y
    # cierre del viernes ANTERIOR propagado hacia delante sin usar futuro.
    friday_close_series = close.where(is_last_bar_of_week)
    prev_friday_close = friday_close_series.shift(1).ffill()

    weekly_return = prev_close / prev_friday_close - 1.0

    # ATR final de cada semana ya cerrada, muestreado solo en las barras
    # de cierre semanal (viernes), y media movil causal sobre las
    # n_semanas semanas COMPLETADAS anteriores (excluyendo la semana en
    # curso mediante shift(1) sobre la subsecuencia de viernes).
    friday_atr_values = expanding_mean_incl_current[is_last_bar_of_week]
    hist_avg_at_fridays = (
        friday_atr_values.shift(1).rolling(window=n_semanas, min_periods=1).mean()
    )
    hist_atr_avg = hist_avg_at_fridays.reindex(idx).ffill()

    return is_last_bar_of_week, weekly_return, weekly_atr_so_far, hist_atr_avg, tr


def indicators(df, umbral_retorno, factor_vol, n_semanas, hold_bars):
    is_last_bar_of_week, weekly_return, weekly_atr_so_far, hist_atr_avg, tr = _weekly_features(
        df, n_semanas
    )

    out = pd.DataFrame(index=df.index)
    out["is_last_bar_of_week"] = is_last_bar_of_week.astype(float)
    out["weekly_return"] = weekly_return
    out["weekly_atr_so_far"] = weekly_atr_so_far
    out["hist_atr_avg"] = hist_atr_avg
    out["true_range"] = tr
    out["vol_ratio"] = weekly_atr_so_far / hist_atr_avg
    return out


def generate_signals(df, umbral_retorno, factor_vol, n_semanas, hold_bars):
    is_last_bar_of_week, weekly_return, weekly_atr_so_far, hist_atr_avg, _tr = _weekly_features(
        df, n_semanas
    )

    cond_retorno = weekly_return < -umbral_retorno
    cond_vol = weekly_atr_so_far <= (factor_vol * hist_atr_avg)

    entries = is_last_bar_of_week & cond_retorno & cond_vol
    entries = entries.fillna(False).astype(bool)

    # Salida fija por tiempo: hold_bars barras despues de la reapertura
    # del lunes, que es la barra inmediatamente siguiente a la de entrada
    # (cierre del viernes). shift(n) con n positivo solo mira hacia atras,
    # por lo que no introduce informacion futura.
    exits = entries.shift(1 + hold_bars).fillna(False).astype(bool)

    return entries, exits