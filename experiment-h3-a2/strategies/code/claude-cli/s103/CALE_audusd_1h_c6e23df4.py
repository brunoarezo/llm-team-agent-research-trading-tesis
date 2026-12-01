import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (2, 12, "int"),
    "hora_fin_tramo": (0, 23, "int"),
}


def indicators(df, hora_entrada, hold_bars, hora_fin_tramo):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx).astype(float)
    hour = pd.Series(idx.hour, index=idx).astype(float)

    dia_valido = dow.isin([1.0, 2.0, 3.0]).astype(float)
    ventana_entrada = (dia_valido.astype(bool) & (hour == float(hora_entrada))).astype(float)
    ventana_fin_tramo = (hour == float(hora_fin_tramo)).astype(float)
    hold_bars_val = pd.Series(float(hold_bars), index=idx)

    out = pd.DataFrame({
        "dow": dow,
        "hour": hour,
        "dia_valido": dia_valido,
        "ventana_entrada": ventana_entrada,
        "ventana_fin_tramo": ventana_fin_tramo,
        "hold_bars": hold_bars_val,
    }, index=idx)
    return out


def generate_signals(df, hora_entrada, hold_bars, hora_fin_tramo):
    idx = df.index
    n = len(idx)

    dow = idx.dayofweek
    hour = idx.hour

    entries_mask = np.isin(dow, [1, 2, 3]) & (hour == int(hora_entrada))
    entries = pd.Series(entries_mask, index=idx)

    exits = pd.Series(False, index=idx)

    entry_positions = np.where(entries_mask)[0]

    for pos in entry_positions:
        entry_time = idx[pos]

        # salida por tiempo: hold_bars barras después de la entrada
        exit_pos_hold = pos + int(hold_bars)
        if exit_pos_hold >= n:
            exit_pos_hold = n - 1

        # fin del tramo asiático: próxima marca horaria con hour == hora_fin_tramo,
        # calculada hacia adelante desde la entrada (sin usar datos futuros, solo
        # aritmética de calendario sobre el propio timestamp de la barra actual)
        if int(hora_fin_tramo) > int(hora_entrada):
            session_end_time = entry_time.normalize() + pd.Timedelta(hours=int(hora_fin_tramo))
        else:
            session_end_time = entry_time.normalize() + pd.Timedelta(days=1, hours=int(hora_fin_tramo))

        exit_pos_session = idx.searchsorted(session_end_time, side="left")
        if exit_pos_session >= n:
            exit_pos_session = n - 1
        elif exit_pos_session <= pos:
            exit_pos_session = n - 1

        exit_pos = min(exit_pos_hold, exit_pos_session)
        exits.iloc[exit_pos] = True

    return entries, exits