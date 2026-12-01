import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_martes": (0.0, 1.5, "float"),
    "ventana_vol": (60, 400, "int"),
    "max_vol": (1.0, 4.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def _tue_return_pct(df):
    """
    Calcula, de forma causal, el retorno porcentual del día de trading
    anterior (p.ej. martes) respecto al día de trading previo a ese
    (p.ej. lunes), usando solo closes de días COMPLETOS anteriores al
    día en curso. El valor se asigna a TODAS las barras del día en
    curso (incluida su primera barra), y nunca usa información del
    propio día en curso ni de barras futuras.
    """
    dates = df.index.normalize()
    unique_dates = pd.Index(sorted(pd.unique(dates)))

    # close de cierre de cada día de trading (última barra observada de ese día)
    daily_close = df.groupby(dates)['close'].last()
    daily_close = daily_close.reindex(unique_dates)

    # close del día anterior (día -1) y del día anterior a ese (día -2),
    # relativos al día "actual" d: ambos son días ya completos antes de
    # que empiece el día d, por lo tanto son información pasada.
    prev1_close = daily_close.shift(1)
    prev2_close = daily_close.shift(2)

    daily_ret_pct = (prev1_close / prev2_close - 1.0) * 100.0

    # mapear el valor diario (conocido al INICIO del día d) a cada barra
    # intradía del día d
    day_to_val = daily_ret_pct.reindex(unique_dates)
    mapped = dates.map(day_to_val)
    return pd.Series(mapped.values, index=df.index, dtype=float)


def _prev_day_dow(df):
    """Día de la semana (0=lunes..6=domingo) del día de trading anterior
    al día en curso, informacion ya conocida al inicio del día actual."""
    dates = df.index.normalize()
    unique_dates = pd.Index(sorted(pd.unique(dates)))
    dow = pd.Series(unique_dates.dayofweek, index=unique_dates)
    prev_dow = dow.shift(1)
    mapped = dates.map(prev_dow)
    return pd.Series(mapped.values, index=df.index, dtype=float)


def indicators(df, umbral_martes, ventana_vol, max_vol, hold_bars):
    close = df['close']
    ret = close.pct_change()

    rolling_vol = ret.rolling(ventana_vol, min_periods=ventana_vol).std()

    # ventana larga (~1 año de barras intradía) para la mediana histórica
    # de volatilidad, calculada de forma causal (expanding/rolling hacia atrás)
    anual_window = max(ventana_vol * 10, 1500)
    vol_median_hist = rolling_vol.rolling(anual_window, min_periods=ventana_vol).median()

    vol_ratio = rolling_vol / vol_median_hist

    tue_return_pct = _tue_return_pct(df)
    prev_day_dow = _prev_day_dow(df)

    dates = df.index.normalize()
    is_first_bar_of_day = pd.Series(dates, index=df.index).ne(
        pd.Series(dates, index=df.index).shift(1)
    )
    is_first_bar_of_day.iloc[0] = True

    out = pd.DataFrame({
        "tue_return_pct": tue_return_pct,
        "rolling_vol": rolling_vol,
        "vol_median_hist": vol_median_hist,
        "vol_ratio": vol_ratio,
        "prev_day_dow": prev_day_dow,
        "is_first_bar_of_day": is_first_bar_of_day.astype(float),
    })
    return out


def generate_signals(df, umbral_martes, ventana_vol, max_vol, hold_bars):
    ind = indicators(df, umbral_martes, ventana_vol, max_vol, hold_bars)

    tue_return_pct = ind["tue_return_pct"]
    vol_ratio = ind["vol_ratio"]
    prev_day_dow = ind["prev_day_dow"]
    is_first_bar_of_day = ind["is_first_bar_of_day"].astype(bool)

    # el día en curso debe ser miércoles (2) -> el día anterior fue martes (1)
    is_wednesday_open = is_first_bar_of_day & (prev_day_dow == 1)

    weak_tuesday = tue_return_pct < -umbral_martes
    low_vol_regime = vol_ratio <= max_vol

    entries = (is_wednesday_open & weak_tuesday & low_vol_regime).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits