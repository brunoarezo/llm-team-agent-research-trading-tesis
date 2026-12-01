import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_semana": (100, 180, "int"),
    "range_bars": (60, 200, "int"),
    "umbral_pos": (0.05, 0.40, "float"),
    "hold_bars": (24, 96, "int"),
    "hora_cierre": (14, 22, "int"),
}


def indicators(df, n_barras_semana, range_bars, umbral_pos, hold_bars, hora_cierre):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max = high.rolling(range_bars, min_periods=range_bars).max()
    roll_min = low.rolling(range_bars, min_periods=range_bars).min()

    rango = roll_max - roll_min
    pos_cierre = (close - roll_min) / rango.replace(0, np.nan)

    ret_semana = close / close.shift(n_barras_semana) - 1.0

    es_viernes_hora = (
        (df.index.dayofweek == 4) & (df.index.hour == hora_cierre)
    ).astype(float)

    out = pd.DataFrame(index=df.index)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["pos_cierre"] = pos_cierre
    out["ret_semana"] = ret_semana
    out["es_viernes_hora"] = es_viernes_hora

    return out


def generate_signals(df, n_barras_semana, range_bars, umbral_pos, hold_bars, hora_cierre):
    ind = indicators(
        df,
        n_barras_semana=n_barras_semana,
        range_bars=range_bars,
        umbral_pos=umbral_pos,
        hold_bars=hold_bars,
        hora_cierre=hora_cierre,
    )

    es_viernes_hora = ind["es_viernes_hora"] > 0.5
    pos_ok = ind["pos_cierre"] < umbral_pos
    ret_ok = ind["ret_semana"] < 0.0

    entries = (es_viernes_hora & pos_ok & ret_ok).fillna(False).astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits