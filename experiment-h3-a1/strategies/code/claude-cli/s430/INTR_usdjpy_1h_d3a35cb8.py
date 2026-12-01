import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "hold_bars": (1, 6, "int"),
    "dip_len": (1, 30, "int"),
}


def indicators(df, entry_hour, hold_bars, dip_len):
    # Convierte el índice (asumido UTC) a hora de Tokio sumando el offset fijo
    # de +9h. Es una transformación determinista del propio timestamp de la
    # barra, no usa información futura.
    tokyo_time = df.index + pd.Timedelta(hours=9)
    tokyo_day = pd.Series(tokyo_time.day, index=df.index)
    tokyo_hour = pd.Series(tokyo_time.hour, index=df.index)

    is_gotobi = (tokyo_day % 5 == 0).astype(float)
    is_entry_hour = (tokyo_hour == entry_hour).astype(float)

    # Máximo de las últimas dip_len barras CERRADAS antes de la actual
    # (shift(1) para no incluir la barra presente): mide si estamos en un
    # retroceso previo al flujo del fix, no en una extensión.
    rolling_max = df["close"].rolling(window=dip_len, min_periods=1).max().shift(1)
    dip_ratio = df["close"] / rolling_max

    out = pd.DataFrame(
        {
            "tokyo_day": tokyo_day,
            "tokyo_hour": tokyo_hour,
            "is_gotobi": is_gotobi,
            "is_entry_hour": is_entry_hour,
            "rolling_max_dip": rolling_max,
            "dip_ratio": dip_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, hold_bars, dip_len):
    ind = indicators(df, entry_hour, hold_bars, dip_len)

    is_gotobi = ind["is_gotobi"] == 1.0
    is_entry_hour = ind["is_entry_hour"] == 1.0
    # Filtro de retroceso: el cierre actual no debe superar el máximo previo
    # (dip_ratio <= 1.0 => close <= rolling_max de las dip_len barras previas)
    not_extended = ind["dip_ratio"] <= 1.0

    entries = (is_gotobi & is_entry_hour & not_extended).fillna(False).astype(bool)

    # Salida hold_bars barras después de la entrada (tras el fix de 9:55 JST),
    # usando solo información ya conocida (desplazamiento hacia adelante de un
    # evento pasado, no una mirada al futuro).
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits