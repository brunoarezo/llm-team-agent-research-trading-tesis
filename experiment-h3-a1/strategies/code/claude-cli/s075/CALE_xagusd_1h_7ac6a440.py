import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 6, "int"),      # día de la semana de entrada (0=lunes ... 6=domingo, pandas dayofweek)
    "entry_hour": (0, 23, "int"),    # hora del día de entrada
    "ret_umbral": (-0.06, 0.02, "float"),  # umbral de retorno semanal previo (fracción, ej. -0.02 = -2%)
    "hold_bars": (4, 96, "int"),     # barras horarias máximas en la posición
}


def _weekly_return_and_level(df):
    """
    Calcula, para cada barra horaria, el retorno de la última semana natural
    YA CERRADA (viernes vs viernes anterior) y el nivel de cierre de esa
    semana ya cerrada (referencia de recuperación).

    No hay look-ahead: el cierre semanal se etiqueta con fecha = viernes + 1
    día (sábado), de modo que solo se propaga hacia adelante (ffill) a partir
    de que la semana está completamente cerrada.
    """
    close = df["close"]

    weekly_close = close.resample("W-FRI").last()
    weekly_close = weekly_close.dropna()
    # Desplazamos la etiqueta al sábado siguiente: garantiza que ninguna
    # barra de ese mismo viernes pueda "ver" su propio cierre semanal.
    weekly_close.index = weekly_close.index + pd.Timedelta(days=1)

    weekly_ret = weekly_close.pct_change()

    combined_index = df.index.union(weekly_close.index)

    weekly_ret_ff = (
        weekly_ret.reindex(combined_index).sort_index().ffill().reindex(df.index)
    )
    prev_week_close_ff = (
        weekly_close.reindex(combined_index).sort_index().ffill().reindex(df.index)
    )

    return weekly_ret_ff, prev_week_close_ff


def _entry_mask(df, entry_dow, entry_hour, ret_umbral):
    weekly_ret_ff, prev_week_close_ff = _weekly_return_and_level(df)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    time_ok = (dow == entry_dow) & (hour == entry_hour)
    weak_prev_week = weekly_ret_ff < ret_umbral

    entries = (time_ok & weak_prev_week).fillna(False)
    return entries, weekly_ret_ff, prev_week_close_ff


def indicators(df, entry_dow, entry_hour, ret_umbral, hold_bars):
    entries, weekly_ret_ff, prev_week_close_ff = _entry_mask(
        df, entry_dow, entry_hour, ret_umbral
    )

    groups = entries.cumsum()
    bars_since_entry = df.groupby(groups).cumcount().astype(float)
    bars_since_entry = bars_since_entry.where(groups > 0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["weekly_return_prev"] = weekly_ret_ff
    out["prev_week_close"] = prev_week_close_ff
    out["dist_to_umbral"] = ret_umbral - weekly_ret_ff
    out["bars_since_entry"] = bars_since_entry
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, entry_dow, entry_hour, ret_umbral, hold_bars):
    entries, weekly_ret_ff, prev_week_close_ff = _entry_mask(
        df, entry_dow, entry_hour, ret_umbral
    )

    groups = entries.cumsum()
    bars_since_entry = df.groupby(groups).cumcount()
    in_open_trade = groups > 0

    hold_exit = in_open_trade & (bars_since_entry >= int(hold_bars))
    recovery_exit = (
        in_open_trade
        & (bars_since_entry >= 1)
        & (df["close"] > prev_week_close_ff)
    )

    exits = (hold_exit | recovery_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits