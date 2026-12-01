import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vent": (8, 52, "int"),        # semanas cerradas usadas para el percentil de retorno del viernes
    "umbral_pct": (0.05, 0.35, "float"),  # percentil bajo de referencia (0.20 = percentil 20)
    "n_ma": (10, 100, "int"),        # periodo de la media movil en barras de 4h
    "hold_bars": (2, 30, "int"),     # barras de 4h que se mantiene la posicion como maximo
}


def _week_close_mask(df):
    # Barra de cierre semanal: el ultimo bloque de 4h del viernes.
    # Se determina con la hora del propio timestamp de cada fila (metadato de
    # calendario ya conocido de antemano), sin comparar con filas futuras.
    dow = df.index.dayofweek
    hour = df.index.hour
    friday = dow == 4
    if friday.any():
        close_hour = hour[friday].max()
    else:
        close_hour = hour.max()
    return friday & (hour == close_hour)


def _rolling_quantile_lagged(values_at_close, is_close, n_vent, umbral_pct):
    # Trabaja solo sobre la subserie de barras de cierre semanal, reindexada
    # con un indice entero (RangeIndex) para que el shift sea puramente
    # posicional y nunca dependa de una frecuencia de DatetimeIndex.
    sub = values_at_close[is_close]
    sub_reset = sub.reset_index(drop=True)
    roll_q = sub_reset.rolling(n_vent, min_periods=n_vent).quantile(umbral_pct)
    roll_q_lagged = roll_q.shift(1)  # shift posicional sobre indice entero: siempre seguro
    roll_q_lagged.index = sub.index  # se restaura el indice temporal original del subconjunto
    return roll_q_lagged.reindex(values_at_close.index)


def indicators(df, n_vent, umbral_pct, n_ma, hold_bars):
    close = df["close"]
    open_ = df["open"]

    is_close = _week_close_mask(df)

    friday_ret = close / open_ - 1.0
    friday_ret_at_close = friday_ret.where(is_close)

    threshold = _rolling_quantile_lagged(friday_ret_at_close, is_close, n_vent, umbral_pct)

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["week_close_flag"] = is_close.astype(float)
    out["friday_return"] = friday_ret_at_close
    out["return_threshold"] = threshold
    out["ma"] = ma
    out["close_minus_ma"] = close - ma
    return out


def generate_signals(df, n_vent, umbral_pct, n_ma, hold_bars):
    close = df["close"]
    open_ = df["open"]

    is_close = _week_close_mask(df)

    friday_ret = close / open_ - 1.0
    friday_ret_at_close = friday_ret.where(is_close)

    threshold = _rolling_quantile_lagged(friday_ret_at_close, is_close, n_vent, umbral_pct)

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    entries = (
        is_close
        & threshold.notna()
        & (friday_ret_at_close < threshold)
        & (close < ma)
    ).fillna(False)

    # Salida A: hold_bars barras de 4h despues de la entrada (shift posicional,
    # sin parametro freq -> nunca dispara NullFrequencyError).
    hold_exit = entries.shift(hold_bars, fill_value=False)

    # Salida B: el precio recupera la media movil.
    ma_exit = (close > ma).fillna(False)

    exits = (hold_exit | ma_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits