import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: Desequilibrio de actividad por hora relativa (EURUSD, 30min)
#
# Señal de entrada: la barra cerrada muestra un volumen de tics muy por
# encima de lo habitual para ESA misma hora del día (comparado solo con
# sesiones anteriores completas -> sin fuga de información futura), el
# cierre queda en la parte alta de su propio rango y el retorno de la
# barra es positivo.
#
# Salida: por tiempo (hold_bars barras), por stop (cierre por debajo del
# low de la barra de entrada) o forzada cuando la hora de la barra alcanza
# session_end_hour. Esta última sustituye a cualquier detección de "última
# barra del día" basada en mirar la barra siguiente (eso sería usar datos
# futuros); en su lugar se usa un corte de hora fijo, conocido de antemano
# a partir del propio timestamp de la barra actual.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "d": (5, 40, "int"),                 # sesiones previas para la media horaria de volumen
    "act_min": (1.2, 3.0, "float"),      # umbral de actividad relativa (volume / media misma hora)
    "cpos_min": (0.5, 0.95, "float"),    # posición mínima del cierre dentro del rango de la barra
    "hold_bars": (1, 10, "int"),         # barras de 30min que se mantiene la posición
    "session_end_hour": (16, 23, "int"), # hora (0-23) a partir de la cual se fuerza el cierre del día
}


def _actividad_horaria(df, d):
    """Ratio volume_barra / media(volume misma hora-del-dia, d sesiones previas).

    Se agrupa por hora-del-dia (df.index.time). Dentro de cada grupo se
    desplaza una posición (shift(1)) para excluir la barra actual y luego
    se promedia sobre una ventana de d ocurrencias PASADAS de esa misma
    hora (rolling hacia atrás). Así la media de cualquier barra usa
    exclusivamente sesiones anteriores completas, nunca la sesión en curso
    ni sesiones futuras.
    """
    time_key = df.index.time
    vol = df["volume"]

    avg_vol_hora = (
        vol.groupby(time_key)
        .transform(lambda s: s.shift(1).rolling(d, min_periods=d).mean())
    )
    avg_vol_hora = avg_vol_hora.replace(0.0, np.nan)

    act = vol / avg_vol_hora
    return act, avg_vol_hora


def indicators(df, d, act_min, cpos_min, hold_bars, session_end_hour):
    act, avg_vol_hora = _actividad_horaria(df, d)

    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    cpos = (df["close"] - df["low"]) / rng

    ret = (df["close"] - df["open"]) / df["open"].replace(0.0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "avg_vol_hora": avg_vol_hora,
            "act": act,
            "cpos": cpos,
            "ret": ret,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, d, act_min, cpos_min, hold_bars, session_end_hour):
    ind = indicators(df, d, act_min, cpos_min, hold_bars, session_end_hour)

    act = ind["act"]
    cpos = ind["cpos"]
    ret = ind["ret"]
    hour = df.index.hour

    # Condición de disparo de flujo anómalo, evaluada barra a barra con
    # información exclusivamente contemporánea o pasada.
    raw_entry_cond = (act >= act_min) & (cpos >= cpos_min) & (ret > 0)
    raw_entry_cond = raw_entry_cond.fillna(False).to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_low = np.nan
    bars_since_entry = 0

    for i in range(n):
        h = hour[i]

        if in_pos:
            bars_since_entry += 1
            stop_hit = close[i] < entry_low
            time_exit = bars_since_entry >= hold_bars
            forced_close = h >= session_end_hour  # corte de hora fijo, no futuro

            if stop_hit or time_exit or forced_close:
                exits[i] = True
                in_pos = False
                entry_low = np.nan
                bars_since_entry = 0
        else:
            # No abrir posiciones nuevas ya sobre la hora de cierre forzado.
            if raw_entry_cond[i] and h < session_end_hour:
                entries[i] = True
                in_pos = True
                entry_low = low[i]
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits