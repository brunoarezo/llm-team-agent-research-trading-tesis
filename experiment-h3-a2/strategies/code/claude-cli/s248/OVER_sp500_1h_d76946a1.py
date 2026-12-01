import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (8, 11, "int"),
    "hora_cierre": (14, 17, "int"),
    "pos_cierre": (0.4, 0.9, "float"),
    "hold_bars": (4, 20, "int"),
}


def _session_ids(df, hora_apertura, hora_cierre):
    """Asigna a cada barra el id de la sesión de contado a la que pertenece.
    Una sesion va desde la barra de hora_apertura (inclusive) hasta la barra
    anterior a la siguiente hora_apertura. Cambia de id cada vez que la hora
    de la barra es igual a hora_apertura, usando solo fechas pasadas/actuales."""
    hours = df.index.hour
    is_open_bar = (hours == hora_apertura).astype(int)
    session_id = is_open_bar.cumsum()
    return session_id


def indicators(df, hora_apertura, hora_cierre, pos_cierre, hold_bars):
    hours = df.index.hour
    session_id = _session_ids(df, hora_apertura, hora_cierre)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Agregados de sesion calculados solo con informacion ya observada
    # (expanding dentro de cada sesion, sin usar barras futuras).
    grp = pd.Series(session_id, index=df.index)
    session_high = high.groupby(grp).cummax()
    session_low = low.groupby(grp).cummin()

    rango = session_high - session_low
    pos_en_rango = (close - session_low) / rango.replace(0.0, np.nan)
    pos_en_rango = pos_en_rango.clip(lower=0.0, upper=1.0)

    es_barra_cierre = (hours == hora_cierre)
    es_barra_apertura = (hours == hora_apertura)

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session_id
    out["session_high"] = session_high
    out["session_low"] = session_low
    out["pos_en_rango"] = pos_en_rango
    out["es_barra_cierre"] = es_barra_cierre.astype(int)
    out["es_barra_apertura"] = es_barra_apertura.astype(int)
    return out


def generate_signals(df, hora_apertura, hora_cierre, pos_cierre, hold_bars):
    ind = indicators(df, hora_apertura, hora_cierre, pos_cierre, hold_bars)

    entries = (ind["es_barra_cierre"] == 1) & (ind["pos_en_rango"] > pos_cierre)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    es_apertura = ind["es_barra_apertura"].to_numpy().astype(bool)
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    idx_entradas = np.where(entries_arr)[0]
    for i in idx_entradas:
        limite = min(i + hold_bars, n - 1)
        salida_fijada = False
        for j in range(i + 1, limite + 1):
            if es_apertura[j]:
                exits_arr[j] = True
                salida_fijada = True
                break
        if not salida_fijada:
            exits_arr[limite] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits