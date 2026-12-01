import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_finales": (1, 4, "int"),
    "umbral_caida": (0.003, 0.02, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, n_barras_finales, umbral_caida, hold_bars):
    close = df["close"]
    open_ = df["open"]
    idx = df.index

    day = pd.Series(idx.date, index=idx)

    # Open de la primera barra de cada día de negociación (causal: la
    # primera barra del día ya ocurrió antes que cualquier barra posterior
    # del mismo día, nunca se usa información futura).
    day_open = open_.groupby(day).transform("first")

    # Retorno de la sesión en curso medido sobre la barra ya cerrada.
    session_return = (close / day_open) - 1.0

    # Tramo final del día de negociación de contado europeo: se fija por la
    # HORA del timestamp de la propia barra (dato ya conocido en el momento
    # de su cierre), no por la posición relativa dentro del total de barras
    # del día (que dependería de cuántas barras quedan por venir, es decir
    # de información futura). Se asume que la sesión de contado europea
    # cierra hacia las 17:00-17:30 local del feed; el tramo final cubre las
    # últimas n_barras_finales horas antes de ese cierre.
    close_hour = 17
    hour_of_bar = pd.Series(idx.hour, index=idx)
    is_final_segment = (hour_of_bar >= (close_hour - n_barras_finales)) & (
        hour_of_bar < close_hour
    )

    out = pd.DataFrame(index=idx)
    out["session_return"] = session_return
    out["is_final_segment"] = is_final_segment.astype(float)
    out["day_open"] = day_open
    return out


def generate_signals(df, n_barras_finales, umbral_caida, hold_bars):
    ind = indicators(df, n_barras_finales, umbral_caida, hold_bars)
    session_return = ind["session_return"]
    is_final_segment = ind["is_final_segment"] > 0.5

    capitulation = session_return < -umbral_caida

    entries = (is_final_segment & capitulation).fillna(False)

    # Salida a hold_bars barras después de la entrada, usando solo
    # información disponible en el momento (desplazamiento hacia adelante
    # de una señal pasada, no hacia atrás).
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits