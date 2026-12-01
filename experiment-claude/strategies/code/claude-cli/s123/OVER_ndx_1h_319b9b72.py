import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (10, 22, "int"),
    "umbral_pos": (0.5, 0.9, "float"),
    "hold_bars": (8, 40, "int"),
}


def indicators(df, hora_cierre, umbral_pos, hold_bars):
    eps = 1e-9

    rng = df["high"] - df["low"]
    pos = (df["close"] - df["low"]) / (rng + eps)

    day_key = pd.Series(df.index.date, index=df.index)
    session_open = df.groupby(day_key)["open"].transform("first")
    daily_return = df["close"] / session_open - 1.0

    is_close_bar = (df.index.hour == hora_cierre).astype(int)

    out = pd.DataFrame(
        {
            "rango": rng,
            "pos_en_rango": pos,
            "apertura_sesion": session_open,
            "retorno_diurno": daily_return,
            "es_barra_cierre": is_close_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, umbral_pos, hold_bars):
    ind = indicators(df, hora_cierre, umbral_pos, hold_bars)

    es_cierre = ind["es_barra_cierre"].astype(bool)
    cierre_fuerte = ind["pos_en_rango"] >= umbral_pos
    dia_positivo = ind["retorno_diurno"] > 0

    entries = (es_cierre & cierre_fuerte & dia_positivo).fillna(False)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits