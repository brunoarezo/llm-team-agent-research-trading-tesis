import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_flujo": (0, 1, "int"),      # 0 = martes-miercoles, 1 = martes-miercoles-jueves
    "tramo_idx": (0, 11, "int"),      # indice de la barra de 2h dentro del dia (0..11) -> hora = tramo_idx*2
    "pct_rango": (0.3, 0.9, "float"), # percentil maximo del rango reciente para participar
    "n_rango": (10, 60, "int"),       # barras de lookback para el rango reciente
    "hold_bars": (1, 12, "int"),      # barras de permanencia tras la entrada
}


def indicators(df, dias_flujo, tramo_idx, pct_rango, n_rango, hold_bars):
    n = int(n_rango)
    if n < 2:
        n = 2

    rolling_high = df["high"].rolling(n, min_periods=n).max()
    rolling_low = df["low"].rolling(n, min_periods=n).min()

    rango = (rolling_high - rolling_low).replace(0.0, np.nan)
    range_position = (df["close"] - rolling_low) / rango
    range_position = range_position.fillna(0.5)
    range_position = range_position.clip(lower=0.0, upper=1.0)

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "rolling_high": rolling_high,
            "rolling_low": rolling_low,
            "range_position": range_position,
            "dow": dow,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dias_flujo, tramo_idx, pct_rango, n_rango, hold_bars):
    ind = indicators(df, dias_flujo, tramo_idx, pct_rango, n_rango, hold_bars)

    if int(dias_flujo) == 0:
        dias_validos = [1, 2]       # martes, miercoles
    else:
        dias_validos = [1, 2, 3]    # martes, miercoles, jueves

    dia_ok = ind["dow"].isin(dias_validos)

    hora_objetivo = float((int(tramo_idx) * 2) % 24)
    hora_ok = ind["hour"] == hora_objetivo

    rango_ok = ind["range_position"] <= float(pct_rango)

    entries = (dia_ok & hora_ok & rango_ok).fillna(False).astype(bool)

    hb = int(hold_bars)
    if hb < 1:
        hb = 1
    exits = entries.shift(hb).fillna(False).astype(bool)

    return entries, exits