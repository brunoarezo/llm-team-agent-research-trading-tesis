import pandas as pd
import numpy as np

PARAM_SPACE = {
    "us_end": (14, 23, "int"),        # hora (en el índice horario) del cierre/asentamiento de la sesión americana
    "session_len": (2, 10, "int"),    # duración en horas de la sesión americana usada para medir su retorno
    "entry_hour": (0, 5, "int"),      # hora de la ventana asiática de baja liquidez donde se entra
    "exit_hour": (6, 11, "int"),      # hora antes de la apertura europea donde se cierra
    "ret_thr": (0.002, 0.02, "float"),  # retorno mínimo de la sesión americana para considerarla "fuerte"
}

# Salvaguarda fija (no es parámetro libre): si por huecos de datos (fin de
# semana, festivos) nunca aparece la barra exit_hour tras una entrada, se
# fuerza el cierre a las MAX_HOLD_BARS barras. No cambia el comportamiento
# normal día a día, solo evita posiciones colgadas indefinidamente.
MAX_HOLD_BARS = 24


def indicators(df, us_end, session_len, entry_hour, exit_hour, ret_thr):
    """
    Calcula el retorno de la sesión americana previa (r_us) y lo propaga
    hacia adelante hasta la siguiente sesión, usando solo información ya
    cerrada.

    r_us_raw en la barra cuya hora == us_end se define como:
        close(barra_us_end) / open(barra_us_end - session_len horas) - 1
    (open.shift(session_len) es estrictamente pasado: nunca usa datos
    futuros). Ese valor solo se registra en las barras de cierre de sesión
    (end_mask) y luego se propaga hacia adelante con ffill (que solo copia
    valores ya conocidos, jamás futuros), de modo que en la ventana
    asiática cada barra "ve" el retorno de la última sesión americana ya
    cerrada.
    """
    hour = df.index.hour

    r_us_raw = df["close"] / df["open"].shift(session_len) - 1.0
    end_mask = hour == us_end
    r_us_at_end = r_us_raw.where(end_mask)
    r_us = r_us_at_end.ffill()

    out = pd.DataFrame(
        {
            "hour": hour,
            "r_us_at_end": r_us_at_end,
            "r_us": r_us,
        },
        index=df.index,
    )
    return out


def generate_signals(df, us_end, session_len, entry_hour, exit_hour, ret_thr):
    ind = indicators(df, us_end, session_len, entry_hour, exit_hour, ret_thr)
    hour = df.index.hour

    # Entrada larga en la ventana asiática de baja liquidez, solo si la
    # sesión americana previa (ya cerrada) fue claramente fuerte.
    entries = (hour == entry_hour) & (ind["r_us"] > ret_thr)
    entries = entries.fillna(False)

    # Salida programada antes de la apertura europea.
    exits = pd.Series(hour == exit_hour, index=df.index)

    # Salvaguarda: cierre forzado tras MAX_HOLD_BARS si exit_hour no
    # aparece (huecos de datos). Solo mira hacia adelante desde una
    # entrada ya conocida, no introduce información futura en la decisión
    # de entrar.
    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        cap_pos = pos + MAX_HOLD_BARS
        if cap_pos < n:
            exits.iloc[cap_pos] = True
        else:
            exits.iloc[-1] = True

    exits = exits.fillna(False)

    return entries, exits