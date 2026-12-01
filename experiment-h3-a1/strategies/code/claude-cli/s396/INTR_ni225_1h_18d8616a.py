import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (2, 6, "int"),
    "umbral_caida": (-0.012, -0.002, "float"),
    "pct_rango_bajo": (0.10, 0.40, "float"),
    "hold_bars": (1, 8, "int"),
}


def _session_id(index):
    # Agrupa las barras por día de sesión (fecha calendario del índice).
    return index.normalize()


def indicators(df, hora_entrada, umbral_caida, pct_rango_bajo, hold_bars):
    sess = _session_id(df.index)
    grp = df.groupby(sess)

    # Posición ordinal de cada barra dentro de su sesión (0 = primera barra del día).
    bar_pos = grp.cumcount()

    # Apertura de la sesión (primer open del día), propagada hacia adelante sin usar futuro.
    session_open = grp["open"].transform("first")

    # Máximo y mínimo acumulados dentro de la sesión, usando solo barras ya cerradas (expanding).
    sess_high_cum = grp["high"].apply(lambda s: s.expanding().max())
    sess_low_cum = grp["low"].apply(lambda s: s.expanding().min())
    sess_high_cum = sess_high_cum.reset_index(level=0, drop=True).sort_index()
    sess_low_cum = sess_low_cum.reset_index(level=0, drop=True).sort_index()

    # Retorno acumulado de la sesión hasta la barra actual (cerrada).
    ret_sesion = (df["close"] / session_open) - 1.0

    # Posición relativa del cierre dentro del rango alto-bajo acumulado de la sesión.
    rango = (sess_high_cum - sess_low_cum).replace(0.0, np.nan)
    pos_en_rango = (df["close"] - sess_low_cum) / rango

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["ret_sesion"] = ret_sesion
    out["pos_en_rango"] = pos_en_rango
    out["sess_high_cum"] = sess_high_cum
    out["sess_low_cum"] = sess_low_cum

    return out


def generate_signals(df, hora_entrada, umbral_caida, pct_rango_bajo, hold_bars):
    ind = indicators(df, hora_entrada, umbral_caida, pct_rango_bajo, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_hora = ind["bar_pos"] == hora_entrada
    cond_caida = ind["ret_sesion"] < umbral_caida
    cond_rango_bajo = ind["pos_en_rango"] <= pct_rango_bajo

    raw_entries = (cond_hora & cond_caida & cond_rango_bajo).fillna(False)

    entry_positions = np.where(raw_entries.to_numpy())[0]

    for pos in entry_positions:
        entries.iloc[pos] = True
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits