import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_apertura": (0, 23, "int"),
    "hora_cierre": (0, 23, "int"),
    "ret_umbral": (-0.03, 0.03, "float"),
    "hold_max": (4, 48, "int"),
}


def _sesion_series(df, hora_apertura, hora_cierre):
    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.normalize(), index=df.index)

    open_en_apertura = df["open"].where(hour == hora_apertura)
    open_apertura_dia = open_en_apertura.groupby(day).ffill()

    ret_sesion = df["close"] / open_apertura_dia - 1.0

    return hour, open_apertura_dia, ret_sesion


def indicators(df, hora_apertura, hora_cierre, ret_umbral, hold_max):
    hour, open_apertura_dia, ret_sesion = _sesion_series(df, hora_apertura, hora_cierre)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour.astype(float)
    out["open_apertura_dia"] = open_apertura_dia
    out["ret_sesion"] = ret_sesion
    out["es_hora_cierre"] = (hour == hora_cierre).astype(float)
    out["es_hora_apertura"] = (hour == hora_apertura).astype(float)
    return out


def generate_signals(df, hora_apertura, hora_cierre, ret_umbral, hold_max):
    hour, open_apertura_dia, ret_sesion = _sesion_series(df, hora_apertura, hora_cierre)

    es_hora_cierre = (hour == hora_cierre)
    es_hora_apertura = (hour == hora_apertura)

    entries = es_hora_cierre & open_apertura_dia.notna() & (ret_sesion < ret_umbral)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    idx_arr = np.arange(n)

    entries_np = entries.to_numpy()
    entry_positions = np.where(entries_np, idx_arr.astype(float), np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill().to_numpy()

    tiene_entrada_previa = ~np.isnan(last_entry_idx)
    bars_since_entry = np.where(
        tiene_entrada_previa, idx_arr - np.nan_to_num(last_entry_idx), 0.0
    )

    salida_por_tiempo = tiene_entrada_previa & (bars_since_entry >= hold_max)

    es_hora_apertura_np = es_hora_apertura.fillna(False).to_numpy()
    exits_np = (es_hora_apertura_np | salida_por_tiempo) & tiene_entrada_previa

    exits = pd.Series(exits_np, index=df.index).astype(bool)

    return entries, exits