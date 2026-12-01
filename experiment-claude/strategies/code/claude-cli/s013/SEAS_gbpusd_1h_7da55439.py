import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),      # hora (en el índice del df) en la que se busca la entrada
    "hold_hours": (1, 12, "int"),      # nº de barras de 1h que se mantiene la posición como máximo
    "ret_thr": (-0.02, 0.02, "float"), # umbral sobre el retorno del día previo (D vs D-1)
    "dow_mode": (0, 2, "int"),         # 0=solo martes, 1=solo miércoles, 2=martes y miércoles
}


def _daily_ret_prev(df):
    """
    Retorno del día natural D (último cierre de D / último cierre del día
    anterior a D - 1), etiquetado en el día siguiente a D (D+1), para poder
    leerse en las barras horarias de "hoy" sin usar información futura.

    - daily_close usa resample('1D').last() sobre datos ya ocurridos: cada
      valor diario solo depende de las barras de ESE día, que en el momento
      en que "hoy" (D+1) empieza ya pertenecen todas al pasado.
    - shift(1) desplaza la etiqueta del retorno de D a D+1: el valor queda
      disponible exactamente cuando el día D ya cerró por completo.
    - El mapeo a las barras horarias se hace por fecha normalizada, así que
      cada barra horaria del día D+1 recibe el mismo valor (conocido antes
      de que empezara D+1), y ninguna barra anterior a ese cierre lo ve.
    """
    daily_close = df["close"].resample("1D").last().dropna()
    daily_ret = daily_close.pct_change()
    daily_ret_next_day = daily_ret.shift(1)  # etiquetado en D+1, calculado con datos de D y D-1

    day_of_bar = pd.Series(df.index.normalize(), index=df.index)
    ret_prev = day_of_bar.map(daily_ret_next_day)
    return ret_prev


def indicators(df, entry_hour, hold_hours, ret_thr, dow_mode):
    ret_prev = _daily_ret_prev(df)
    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... domingo=6

    out = pd.DataFrame(
        {
            "ret_prev": ret_prev,
            "hour": hour,
            "dow": dow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, hold_hours, ret_thr, dow_mode):
    ind = indicators(df, entry_hour, hold_hours, ret_thr, dow_mode)

    if dow_mode <= 0:
        dow_set = {1}       # martes
    elif dow_mode == 1:
        dow_set = {2}       # miércoles
    else:
        dow_set = {1, 2}    # martes y miércoles

    dow_mask = ind["dow"].isin(dow_set)
    hour_mask = ind["hour"] == entry_hour
    ret_signal = ind["ret_prev"] < ret_thr  # NaN -> False automáticamente

    entries = (hour_mask & dow_mask & ret_signal).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    dates = df.index.normalize().values
    entry_positions = np.flatnonzero(entries.values)

    for pos in entry_positions:
        entry_date = dates[pos]
        window_end = min(pos + hold_hours, n - 1)

        exit_pos = window_end
        # Busca, dentro de la ventana de hold_hours, la primera barra cuya
        # FECHA PROPIA (conocida en el momento en que esa barra ocurre, no
        # antes) ya pertenece a un día distinto al de la entrada. Esa barra
        # es la primera confirmación causal de que el día natural de la
        # entrada ha terminado, así que se cierra ahí en vez de esperar a
        # "adivinar" cuál habría sido la última barra del día anterior.
        for j in range(pos + 1, window_end + 1):
            if dates[j] != entry_date:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits