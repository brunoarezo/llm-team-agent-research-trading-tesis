import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_barras": (10, 60, "int"),
    "cuartil_umbral": (0.1, 0.5, "float"),
    "hold_barras": (1, 10, "int"),
    "hora_cierre": (14, 23, "int"),
}


def indicators(df, rango_barras, cuartil_umbral, hold_barras, hora_cierre):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Rango de las `rango_barras` barras COMPLETADAS anteriores a la barra
    # actual (shift(1) antes del rolling garantiza que la barra actual nunca
    # entra en su propio rango).
    range_low = low.shift(1).rolling(rango_barras, min_periods=rango_barras).min()
    range_high = high.shift(1).rolling(rango_barras, min_periods=rango_barras).max()
    quartile_threshold = range_low + cuartil_umbral * (range_high - range_low)

    # Apertura de la sesión diaria: el primer `open` observado ese día
    # calendario. Es información ya conocida en cualquier barra de ese
    # mismo día (nunca depende de barras futuras dentro del día).
    day_key = df.index.floor("D")
    day_open = open_.groupby(day_key).transform("first")

    # Retorno acumulado de la sesión hasta la barra actual (no se shiftea
    # aquí; el shift causal para usarlo "hasta la barra previa" se aplica en
    # generate_signals).
    session_return = (close - day_open) / day_open

    # Marca horaria fija (no depende de ninguna otra barra, pasada ni
    # futura): solo del propio timestamp de la barra actual.
    dow = df.index.dayofweek
    hour = df.index.hour
    es_viernes_hora_cierre = ((dow == 4) & (hour == hora_cierre)).astype(int)

    out = pd.DataFrame(
        {
            "range_low": range_low,
            "range_high": range_high,
            "quartile_threshold": quartile_threshold,
            "day_open": day_open,
            "session_return": session_return,
            "es_viernes_hora_cierre": es_viernes_hora_cierre,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rango_barras, cuartil_umbral, hold_barras, hora_cierre):
    ind = indicators(df, rango_barras, cuartil_umbral, hold_barras, hora_cierre)

    close = df["close"]
    high = df["high"]

    # Retorno de sesión evaluado hasta la barra PREVIA (causal: shift(1)).
    session_return_prev = ind["session_return"].shift(1)

    cond_time = ind["es_viernes_hora_cierre"] == 1
    cond_quartile = close <= ind["quartile_threshold"]
    cond_session = session_return_prev < 0

    entries = (cond_time & cond_quartile & cond_session).fillna(False)
    entries = entries & ind["quartile_threshold"].notna() & session_return_prev.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.to_numpy())[0]
    range_high_vals = ind["range_high"].to_numpy()
    high_vals = high.to_numpy()

    for pos in entry_positions:
        stop_level = range_high_vals[pos]
        max_j = min(pos + hold_barras, n - 1)
        exit_pos = max_j
        if not np.isnan(stop_level):
            for j in range(pos + 1, max_j + 1):
                if high_vals[j] > stop_level:
                    exit_pos = j
                    break
        exits.iloc[exit_pos] = True

    return entries, exits