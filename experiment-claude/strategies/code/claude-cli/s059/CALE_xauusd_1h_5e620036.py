import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_ret": (0.001, 0.010, "float"),
    "hora_fix": (12, 17, "int"),
    "hold_bars": (1, 8, "int"),
    "lookback_dias": (1, 3, "int"),
}


def _prev_day_return(df, lookback_dias):
    # Cierre del último bar de cada día natural
    day = df.index.normalize()
    daily_close = pd.Series(df["close"].values, index=df.index).groupby(day).last()
    # Retorno del día previo (cerrado) respecto a `lookback_dias` días atrás,
    # sin usar ningún dato del día en curso.
    daily_ret = daily_close.pct_change(lookback_dias)
    # Mapear el retorno del día natural anterior a cada barra del día en curso.
    day_series = pd.Series(day, index=df.index)
    prev_day = day_series - pd.Timedelta(days=1)
    ret_por_barra = prev_day.map(daily_ret)
    return ret_por_barra


def indicators(df, umbral_ret, hora_fix, hold_bars, lookback_dias):
    prev_ret = _prev_day_return(df, lookback_dias)
    hora = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["prev_day_return"] = prev_ret
    out["hora"] = hora
    out["es_hora_fix"] = (hora == hora_fix).astype(int)
    out["jornada_debil"] = (prev_ret < -umbral_ret).astype(int)
    return out


def generate_signals(df, umbral_ret, hora_fix, hold_bars, lookback_dias):
    ind = indicators(df, umbral_ret, hora_fix, hold_bars, lookback_dias)

    condicion_debilidad = ind["prev_day_return"] < -umbral_ret
    en_hora_fix = df.index.hour == hora_fix

    entries = (condicion_debilidad & en_hora_fix).fillna(False)
    entries = entries.astype(bool)

    entry_idx = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits