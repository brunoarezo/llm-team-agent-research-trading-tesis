import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "umbral_max": (0.5, 3.0, "float"),
    "hold_bars": (1, 4, "int"),
    "hora_inicio_solape": (13, 15, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def _compute_session_frame(df, hora_inicio_solape):
    """Para cada sesión (día), calcula con las barras HASTA (y sin incluir)
    la barra de apertura del solape:
      - ret_eu: retorno acumulado del tramo europeo (close_pre_solape / open_sesion - 1)
      - vol_eu: volumen acumulado del tramo europeo
      - low_eu: mínimo de low del tramo europeo
      - idx_overlap: posición (Timestamp) de la primera barra con hour >= hora_inicio_solape
    Todo construido solo con información estrictamente anterior a la barra de solape.
    """
    dates = _session_date(df.index)
    hours = df.index.hour

    out_rows = []
    for day, day_idx in df.groupby(dates).groups.items():
        day_idx = df.index[df.index.isin(day_idx)]
        day_hours = day_idx.hour
        pre_mask = day_hours < hora_inicio_solape
        overlap_mask = day_hours >= hora_inicio_solape
        if not pre_mask.any() or not overlap_mask.any():
            continue
        pre_idx = day_idx[pre_mask]
        overlap_first = day_idx[overlap_mask][0]

        open_sesion = df.loc[pre_idx[0], "open"]
        close_pre = df.loc[pre_idx[-1], "close"]
        ret_eu = close_pre / open_sesion - 1.0
        vol_eu = df.loc[pre_idx, "volume"].sum()
        low_eu = df.loc[pre_idx, "low"].min()

        out_rows.append(
            {
                "date": day,
                "overlap_bar": overlap_first,
                "ret_eu": ret_eu,
                "vol_eu": vol_eu,
                "low_eu": low_eu,
            }
        )

    session_df = pd.DataFrame(out_rows).set_index("date").sort_index()
    return session_df


def indicators(df, ventana, umbral_max, hold_bars, hora_inicio_solape):
    session_df = _compute_session_frame(df, hora_inicio_solape)

    # Estadísticos calculados SOLO con sesiones estrictamente anteriores
    # (shift(1) a nivel de sesión antes de usar rolling), por lo que en la
    # barra de solape de la sesión actual no se usa información de la propia
    # sesión ni de sesiones futuras.
    ret_eu_prev_sessions = session_df["ret_eu"].shift(1)
    vol_eu_prev_sessions = session_df["vol_eu"].shift(1)

    session_df["eu_std_prev"] = ret_eu_prev_sessions.rolling(ventana, min_periods=ventana).std()
    session_df["vol_med_prev"] = vol_eu_prev_sessions.rolling(ventana, min_periods=ventana).median()

    # Mapear los valores por sesión a la barra de solape correspondiente,
    # e intraday al resto de barras (ffill solo dentro de la sesión, nunca
    # hacia adelante entre sesiones distintas de forma indebida).
    out = pd.DataFrame(index=df.index)
    out["ret_eu"] = np.nan
    out["vol_eu"] = np.nan
    out["low_eu"] = np.nan
    out["eu_std_prev"] = np.nan
    out["vol_med_prev"] = np.nan

    for day, row in session_df.iterrows():
        bar = row["overlap_bar"]
        out.loc[bar, "ret_eu"] = row["ret_eu"]
        out.loc[bar, "vol_eu"] = row["vol_eu"]
        out.loc[bar, "low_eu"] = row["low_eu"]
        out.loc[bar, "eu_std_prev"] = row["eu_std_prev"]
        out.loc[bar, "vol_med_prev"] = row["vol_med_prev"]

    return out


def generate_signals(df, ventana, umbral_max, hold_bars, hora_inicio_solape):
    ind = indicators(df, ventana, umbral_max, hold_bars, hora_inicio_solape)

    is_overlap_bar = ind["ret_eu"].notna()

    cond_ret_positivo = ind["ret_eu"] > 0
    cond_ret_moderado = ind["ret_eu"] < (umbral_max * ind["eu_std_prev"])
    cond_volumen = ind["vol_eu"] > ind["vol_med_prev"]

    entries = is_overlap_bar & cond_ret_positivo & cond_ret_moderado & cond_volumen
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)

    for pos in entry_positions:
        low_eu = ind["low_eu"].iloc[pos]
        exit_pos = min(pos + hold_bars, len(df) - 1)

        closed = False
        for p in range(pos + 1, exit_pos + 1):
            if df["close"].iloc[p] < low_eu:
                exits.iloc[p] = True
                closed = True
                break
        if not closed:
            exits.iloc[exit_pos] = True

    return entries, exits