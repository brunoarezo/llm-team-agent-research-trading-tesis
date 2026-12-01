import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (19, 23, "int"),
    "hora_apertura": (12, 16, "int"),
    "umbral_caida_max": (0.0, 0.08, "float"),
    "max_barras_tramo": (20, 90, "int"),
}


def _tramo_nocturno(df, hora_cierre, hora_apertura):
    hour = df.index.hour
    day = df.index.normalize()

    is_close_bar = pd.Series(hour == hora_cierre, index=df.index)
    is_open_bar = pd.Series(hour == hora_apertura, index=df.index)

    # Precio de referencia de apertura de la sesion de contado del dia en
    # curso, propagado hacia adelante solo dentro del mismo dia (causal,
    # nunca usa barras futuras).
    open_price = df["close"].where(is_open_bar)
    session_open = open_price.groupby(day).ffill()

    intraday_return = (df["close"] - session_open) / session_open

    bar_pos = pd.Series(np.arange(len(df)), index=df.index)

    return hour, is_close_bar, is_open_bar, session_open, intraday_return, bar_pos


def indicators(df, hora_cierre, hora_apertura, umbral_caida_max, max_barras_tramo):
    hour, is_close_bar, is_open_bar, session_open, intraday_return, bar_pos = (
        _tramo_nocturno(df, hora_cierre, hora_apertura)
    )

    filtro_entrada_ok = intraday_return >= -umbral_caida_max
    entrada_potencial = is_close_bar & filtro_entrada_ok.fillna(False)

    last_entry_bar = bar_pos.where(entrada_potencial).ffill()
    bars_since_entry = bar_pos - last_entry_bar

    out = pd.DataFrame(index=df.index)
    out["hora"] = hour
    out["session_open"] = session_open
    out["intraday_return"] = intraday_return
    out["bars_since_entry"] = bars_since_entry
    return out


def generate_signals(df, hora_cierre, hora_apertura, umbral_caida_max, max_barras_tramo):
    hour, is_close_bar, is_open_bar, session_open, intraday_return, bar_pos = (
        _tramo_nocturno(df, hora_cierre, hora_apertura)
    )

    filtro_entrada_ok = intraday_return >= -umbral_caida_max
    entries = (is_close_bar & filtro_entrada_ok.fillna(False)).fillna(False)

    last_entry_bar = bar_pos.where(entries).ffill()
    bars_since_entry = bar_pos - last_entry_bar
    hay_posicion_abierta = bars_since_entry.notna()

    salida_horaria = is_open_bar & hay_posicion_abierta
    salida_forzosa = hay_posicion_abierta & (bars_since_entry >= max_barras_tramo)

    exits = (salida_horaria | salida_forzosa).fillna(False)

    return entries, exits