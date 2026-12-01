import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_semana": (10, 50, "int"),
    "pct_bajo": (0.05, 0.45, "float"),
    "hold_bars": (1, 8, "int"),
    "hora_cierre": (10, 23, "int"),
}


def indicators(df, ventana_semana, pct_bajo, hold_bars, hora_cierre):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_high = high.rolling(window=ventana_semana, min_periods=ventana_semana).max()
    roll_low = low.rolling(window=ventana_semana, min_periods=ventana_semana).min()
    rango = roll_high - roll_low
    rango_valido = rango.replace(0, np.nan)
    rel_pos = (close - roll_low) / rango_valido

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    horas_disponibles = np.sort(pd.unique(hour.values))
    hora_objetivo = horas_disponibles[np.argmin(np.abs(horas_disponibles - hora_cierre))]

    es_viernes_cierre = ((dow == 4) & (hour == hora_objetivo)).astype(float)

    out = pd.DataFrame(
        {
            "roll_high": roll_high,
            "roll_low": roll_low,
            "rango": rango,
            "rel_pos": rel_pos,
            "es_viernes_cierre": es_viernes_cierre,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_semana, pct_bajo, hold_bars, hora_cierre):
    ind = indicators(df, ventana_semana, pct_bajo, hold_bars, hora_cierre)

    rango_valido = ind["rango"].notna() & (ind["rango"] > 0)
    es_viernes_cierre = ind["es_viernes_cierre"] > 0.5
    absorcion_baja = ind["rel_pos"] <= pct_bajo

    entries = (es_viernes_cierre & rango_valido & absorcion_baja).fillna(False).astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits