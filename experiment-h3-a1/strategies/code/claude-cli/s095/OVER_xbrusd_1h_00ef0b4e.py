import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (12, 16, "int"),
    "hora_cierre": (19, 23, "int"),
    "ret_max": (-0.5, 0.5, "float"),
    "hold_bars": (4, 16, "int"),
}


def indicators(df, hora_apertura, hora_cierre, ret_max, hold_bars):
    hora_apertura = int(hora_apertura)
    hora_cierre = int(hora_cierre)
    hold_bars = int(hold_bars)

    idx_hour = df.index.hour

    close_apertura = pd.Series(np.where(idx_hour == hora_apertura, df["close"], np.nan), index=df.index)
    close_apertura = close_apertura.ffill()

    close_cierre = pd.Series(np.where(idx_hour == hora_cierre, df["close"], np.nan), index=df.index)
    close_cierre_barra = close_cierre.copy()
    close_cierre = close_cierre.ffill()

    ret_sesion = (close_cierre - close_apertura) / close_apertura * 100.0

    out = pd.DataFrame(index=df.index)
    out["close_apertura"] = close_apertura
    out["close_cierre"] = close_cierre
    out["ret_sesion_pct"] = ret_sesion
    out["es_barra_cierre"] = close_cierre_barra.notna()

    return out


def generate_signals(df, hora_apertura, hora_cierre, ret_max, hold_bars):
    hora_apertura = int(hora_apertura)
    hora_cierre = int(hora_cierre)
    hold_bars = int(hold_bars)

    ind = indicators(df, hora_apertura, hora_cierre, ret_max, hold_bars)

    idx_hour = df.index.hour
    es_barra_cierre = (idx_hour == hora_cierre)

    ret_sesion_valido = ind["ret_sesion_pct"].notna()
    condicion_debil = ind["ret_sesion_pct"] <= ret_max

    entries = pd.Series(es_barra_cierre & ret_sesion_valido.values & condicion_debil.values, index=df.index)

    entry_positions = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits