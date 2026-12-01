import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_semana": (0.001, 0.02, "float"),   # 0.1% a 2% de caida semanal previa
    "ventana_larga": (20, 120, "int"),         # barras para la media de medio plazo
    "hold_bars": (3, 20, "int"),                # barras en posicion
    "objetivo_pct": (0.002, 0.03, "float"),     # objetivo de ganancia acumulada
}


def _prev_week_return(df):
    """Retorno de la semana previa (cierre ultimo dia habil vs cierre primer bar),
    alineado sin fuga: a cada barra se le asigna el retorno de la semana YA cerrada
    anterior a la semana en curso."""
    close = df["close"]
    week_period = df.index.to_period("W-SUN")  # semanas lunes-domingo

    grouped = close.groupby(week_period)
    week_first = grouped.transform("first") * 0 + grouped.first()  # placeholder no usado
    # calculo real por semana (una fila por semana)
    first_by_week = grouped.first()
    last_by_week = grouped.last()
    week_return = (last_by_week - first_by_week) / first_by_week

    # la semana en curso usa el retorno de la semana INMEDIATAMENTE anterior ya cerrada
    week_return_prev = week_return.shift(1)

    prev_ret_per_bar = week_period.map(week_return_prev)
    prev_ret_per_bar = pd.Series(prev_ret_per_bar, index=df.index, dtype=float)
    return prev_ret_per_bar


def indicators(df, umbral_semana, ventana_larga, hold_bars, objetivo_pct):
    close = df["close"]

    long_ma = close.rolling(ventana_larga, min_periods=ventana_larga).mean()
    prev_week_ret = _prev_week_return(df)

    is_first_bday = pd.Series(df.index.weekday == 0, index=df.index)  # lunes

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["long_ma"] = long_ma
    out["prev_week_return"] = prev_week_ret
    out["is_monday"] = is_first_bday
    out["trend_ok"] = close > long_ma
    out["weak_prev_week"] = prev_week_ret < -umbral_semana
    return out


def generate_signals(df, umbral_semana, ventana_larga, hold_bars, objetivo_pct):
    close = df["close"]
    long_ma = close.rolling(ventana_larga, min_periods=ventana_larga).mean()
    prev_week_ret = _prev_week_return(df)
    is_monday = pd.Series(df.index.weekday == 0, index=df.index)

    raw_setup = (
        is_monday
        & prev_week_ret.notna()
        & long_ma.notna()
        & (prev_week_ret < -umbral_semana)
        & (close > long_ma)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    setup_vals = raw_setup.values
    n = len(df)

    in_position = False
    entry_price = 0.0
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if setup_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            cum_ret = (close_vals[i] - entry_price) / entry_price
            if bars_in_trade >= hold_bars or cum_ret >= objetivo_pct:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                bars_in_trade = 0

    return entries, exits