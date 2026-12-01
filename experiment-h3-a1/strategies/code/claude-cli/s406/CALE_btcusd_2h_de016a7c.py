import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "ventana_barras": (1, 8, "int"),
    "umbral_finsemana": (0.0, 300.0, "float"),
    "filtro_tendencia": (40, 200, "int"),
    "hold_bars": (1, 10, "int"),
}


def _weekend_return_por_barra(df):
    """
    Calcula, para cada barra, el retorno acumulado del ULTIMO fin de semana
    ya cerrado (close del domingo / close del viernes - 1), disponible a
    partir del lunes (inclusive) y mantenido hasta el próximo fin de semana
    mediante forward-fill (solo usa información pasada).
    """
    date_s = pd.Series(df.index.normalize(), index=df.index)
    close = df["close"]

    daily_close = close.groupby(date_s).last().sort_index()
    weekday_daily = daily_close.index.dayofweek

    sundays = daily_close.index[weekday_daily == 6]
    fridays_needed = sundays - pd.Timedelta(days=2)
    valid_mask = fridays_needed.isin(daily_close.index)

    sundays_valid = sundays[valid_mask]
    fridays_valid = fridays_needed[valid_mask]

    friday_close_vals = daily_close.loc[fridays_valid].values
    sunday_close_vals = daily_close.loc[sundays_valid].values

    with np.errstate(divide="ignore", invalid="ignore"):
        weekend_ret_vals = sunday_close_vals / friday_close_vals - 1.0

    monday_dates = sundays_valid + pd.Timedelta(days=1)
    weekend_series = pd.Series(weekend_ret_vals, index=monday_dates).sort_index()

    # El valor queda materializado a partir del lunes y se propaga hacia
    # adelante (ffill), nunca hacia atrás: es 100% causal.
    weekend_daily = weekend_series.reindex(daily_close.index).ffill()

    weekend_return_bar = date_s.map(weekend_daily)
    bar_in_day = pd.Series(np.arange(len(df)), index=df.index).groupby(date_s).cumcount()
    weekday_bar = pd.Series(df.index.dayofweek, index=df.index)

    return weekday_bar, bar_in_day, weekend_return_bar


def indicators(df, dia_entrada, ventana_barras, umbral_finsemana, filtro_tendencia, hold_bars):
    close = df["close"]

    weekday_bar, bar_in_day, weekend_return_bar = _weekend_return_por_barra(df)
    sma_tendencia = close.rolling(window=filtro_tendencia, min_periods=filtro_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday_bar.astype(float)
    out["bar_in_day"] = bar_in_day.astype(float)
    out["weekend_return"] = weekend_return_bar.astype(float)
    out["sma_tendencia"] = sma_tendencia
    out["umbral_finsemana_frac"] = -float(umbral_finsemana) / 10000.0
    out["ventana_barras_val"] = float(ventana_barras)
    out["dia_entrada_val"] = float(dia_entrada)
    out["hold_bars_val"] = float(hold_bars)
    return out


def generate_signals(df, dia_entrada, ventana_barras, umbral_finsemana, filtro_tendencia, hold_bars):
    ind = indicators(df, dia_entrada, ventana_barras, umbral_finsemana, filtro_tendencia, hold_bars)
    close = df["close"]

    umbral_frac = -float(umbral_finsemana) / 10000.0  # umbral_finsemana/100 por ciento, en fracción

    cond_dia = ind["weekday"] == dia_entrada
    cond_ventana = ind["bar_in_day"] < ventana_barras
    cond_finsemana = ind["weekend_return"] < umbral_frac
    cond_tendencia = close > ind["sma_tendencia"]

    entries = (cond_dia & cond_ventana & cond_finsemana & cond_tendencia).fillna(False)
    entries = entries.astype(bool)

    # Salida a hold_bars barras de la entrada (puramente mecánico, sin
    # usar información futura: es un desplazamiento hacia adelante de una
    # señal ya conocida).
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits