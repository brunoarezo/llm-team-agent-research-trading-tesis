import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_offset": (1, 3, "int"),
    "trend_lookback": (10, 40, "int"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, entry_offset, trend_lookback, hold_bars):
    close = df["close"]

    # Media móvil de tendencia: solo usa barras pasadas y la actual (causal).
    trend_ma = close.rolling(window=trend_lookback, min_periods=trend_lookback).mean()

    dow = df.index.dayofweek      # 0=lunes ... 4=viernes
    hour = df.index.hour
    slot = hour // 4              # slot horario dentro del día (asume barras de 4h: 0,4,8,12,16,20)

    # Posición dentro del día contando desde el final de la jornada, usando SOLO
    # la marca de tiempo de la propia barra (no se mira ninguna barra futura).
    # Última ranura horaria típica de un día de 4h es la 5 (hora 20:00).
    last_slot_of_day = 5
    pos_from_end_of_day = last_slot_of_day - slot

    # Solo tiene sentido como "fin de semana" cuando es viernes.
    pos_from_end_fri = pd.Series(
        np.where(dow == 4, pos_from_end_of_day, np.nan),
        index=df.index,
    )

    # Posición desde el inicio del día (para el lunes de reapertura).
    pos_from_start_mon = pd.Series(
        np.where(dow == 0, slot, np.nan),
        index=df.index,
    )

    out = pd.DataFrame(
        {
            "trend_ma": trend_ma,
            "pos_from_end_fri": pos_from_end_fri,
            "pos_from_start_mon": pos_from_start_mon,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_offset, trend_lookback, hold_bars):
    ind = indicators(df, entry_offset, trend_lookback, hold_bars)
    close = df["close"]
    dow = df.index.dayofweek

    # Entrada: barra número `entry_offset` contando desde el final de la semana
    # (viernes), y el cierre está por debajo de la media de tendencia (el franco
    # ya se apreció hacia el cierre semanal).
    entries = (
        (dow == 4)
        & (ind["pos_from_end_fri"] == (entry_offset - 1))
        & (close < ind["trend_ma"])
    )
    entries = entries.fillna(False).astype(bool)

    # Salida: barra número `hold_bars` de la semana siguiente, contando desde la
    # reapertura (lunes).
    exits = (dow == 0) & (ind["pos_from_start_mon"] == (hold_bars - 1))
    exits = exits.fillna(False).astype(bool)

    return entries, exits