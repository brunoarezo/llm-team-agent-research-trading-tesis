import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 5, "int"),
    "gap_max": (0.005, 0.03, "float"),
    "hold_bars": (1, 5, "int"),
    "dow_mask": (2, 12, "int"),
}


def _dow_set_from_mask(dow_mask):
    dias = [0, 1, 2, 3, 4]
    mask = int(dow_mask)
    activos = [d for i, d in enumerate(dias) if (mask >> i) & 1]
    if not activos:
        activos = [1, 2]
    return set(activos)


def indicators(df, hora_entrada, gap_max, hold_bars, dow_mask):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour_idx = df.groupby(dow_dummy_key(idx)).cumcount() if False else None

    fecha = idx.normalize()
    barra_del_dia = pd.Series(range(len(idx)), index=idx)
    barra_del_dia = barra_del_dia.groupby(fecha).cumcount()

    prev_close_dia = df["close"].groupby(fecha).transform("first").shift(1)
    primer_close_dia = df.groupby(fecha)["close"].transform("first")
    cierre_anterior = df["close"].shift(1)
    apertura_dia = df.groupby(fecha)["open"].transform("first")
    cierre_dia_previo = apertura_dia.where(barra_del_dia == 0)
    cierre_dia_previo = cierre_dia_previo.groupby(fecha).transform("first")

    dias_unicos = pd.Series(fecha.unique())
    cierre_prev_dict = {}
    ultimo_cierre = None
    for d in dias_unicos.sort_values():
        cierre_prev_dict[d] = ultimo_cierre
        cierres_dia = df.loc[fecha == d, "close"]
        if len(cierres_dia) > 0:
            ultimo_cierre = cierres_dia.iloc[-1]
    cierre_prev_serie = fecha.map(cierre_prev_dict)
    cierre_prev_serie = pd.Series(cierre_prev_serie, index=idx)

    gap_ret = (apertura_dia - cierre_prev_serie) / cierre_prev_serie

    out = pd.DataFrame(index=idx)
    out["barra_del_dia"] = barra_del_dia
    out["dow"] = dow
    out["gap_ret"] = gap_ret
    out["gap_abs"] = gap_ret.abs()
    out["es_hora_entrada"] = (barra_del_dia == hora_entrada).astype(int)
    return out


def dow_dummy_key(idx):
    return idx.normalize()


def generate_signals(df, hora_entrada, gap_max, hold_bars, dow_mask):
    ind = indicators(df, hora_entrada, gap_max, hold_bars, dow_mask)
    dow_set = _dow_set_from_mask(dow_mask)

    en_dia_valido = ind["dow"].isin(dow_set)
    en_hora = ind["barra_del_dia"] == hora_entrada
    gap_ok = ind["gap_abs"] <= gap_max

    entries = (en_dia_valido & en_hora & gap_ok).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    low = df["low"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        entry_low = low[i]
        salida_forzada = i + int(hold_bars)
        j = i + 1
        disparado = False
        limite = min(salida_forzada, n - 1)
        while j <= limite:
            if low[j] < entry_low:
                exits.iloc[j] = True
                disparado = True
                break
            j += 1
        if not disparado:
            k = min(salida_forzada, n - 1)
            exits.iloc[k] = True

    return entries, exits