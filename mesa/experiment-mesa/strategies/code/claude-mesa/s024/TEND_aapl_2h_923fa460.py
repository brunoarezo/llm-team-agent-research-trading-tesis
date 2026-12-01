import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v_thr": (1.0, 2.0, "float"),
    "cpos_min": (0.5, 0.9, "float"),
}

# Constantes del mecanismo (no son ejes libres: no discriminan o son inertes)
ENTRY_HOUR = 16
EXIT_HOUR = 22
MEDIAN_WINDOW = 60


def _session_entry_table(df):
    """Construye una tabla a nivel de sesion con los valores de la barra
    de hora ENTRY_HOUR (volumen, cpos, rango), indexada por fecha de sesion."""
    hours = df.index.hour
    session_date = df.index.normalize()

    rng = df["high"] - df["low"]
    cpos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    is_entry_hour = hours == ENTRY_HOUR

    tmp = pd.DataFrame(
        {
            "session": session_date,
            "vol16": df["volume"].values,
            "cpos16": cpos.values,
            "range16": rng.values,
        },
        index=df.index,
    )
    tmp = tmp[is_entry_hour]
    # a lo sumo una barra de hora ENTRY_HOUR por sesion; "first" por robustez
    entry_rows = tmp.groupby("session").first()
    return entry_rows


def indicators(df, v_thr, cpos_min):
    entry_rows = _session_entry_table(df)

    # mediana sobre las 60 sesiones PREVIAS (excluye la actual) -> sin fuga de futuro
    median_vol = (
        entry_rows["vol16"]
        .shift(1)
        .rolling(MEDIAN_WINDOW, min_periods=MEDIAN_WINDOW)
        .median()
    )
    rel_vol = entry_rows["vol16"] / median_vol

    session_date = df.index.normalize()
    entry_mask = df.index.hour == ENTRY_HOUR

    ind = pd.DataFrame(
        index=df.index,
        columns=["vol16", "median_vol60", "rel_vol", "cpos16", "range16"],
        dtype=float,
    )

    mapped_vol16 = pd.Series(session_date.map(entry_rows["vol16"]), index=df.index)
    mapped_cpos16 = pd.Series(session_date.map(entry_rows["cpos16"]), index=df.index)
    mapped_range16 = pd.Series(session_date.map(entry_rows["range16"]), index=df.index)
    mapped_median = pd.Series(session_date.map(median_vol), index=df.index)
    mapped_rel = pd.Series(session_date.map(rel_vol), index=df.index)

    ind.loc[entry_mask, "vol16"] = mapped_vol16[entry_mask]
    ind.loc[entry_mask, "cpos16"] = mapped_cpos16[entry_mask]
    ind.loc[entry_mask, "range16"] = mapped_range16[entry_mask]
    ind.loc[entry_mask, "median_vol60"] = mapped_median[entry_mask]
    ind.loc[entry_mask, "rel_vol"] = mapped_rel[entry_mask]

    return ind


def generate_signals(df, v_thr, cpos_min):
    entry_rows = _session_entry_table(df)

    median_vol = (
        entry_rows["vol16"]
        .shift(1)
        .rolling(MEDIAN_WINDOW, min_periods=MEDIAN_WINDOW)
        .median()
    )

    valid_range = entry_rows["range16"] > 0
    valid_median = median_vol.notna()
    vol_ok = entry_rows["vol16"] >= (v_thr * median_vol)
    cpos_ok = entry_rows["cpos16"] >= cpos_min

    entry_signal_by_session = valid_range & valid_median & vol_ok & cpos_ok
    sessions_with_entry = set(entry_rows.index[entry_signal_by_session])

    hours = df.index.hour
    session_date = df.index.normalize()
    entry_hour_mask = hours == ENTRY_HOUR

    mapped_entry = pd.Series(
        session_date.map(entry_signal_by_session), index=df.index
    ).fillna(False).astype(bool)

    entries = entry_hour_mask & mapped_entry

    # barra de salida por sesion: cierre de la barra de hora EXIT_HOUR,
    # o la ultima barra disponible de la sesion si esa hora no existe.
    exits = pd.Series(False, index=df.index)
    for sess_date, group in df.groupby(session_date):
        if sess_date not in sessions_with_entry:
            continue
        g_hours = group.index.hour
        exit_candidates = group.index[g_hours == EXIT_HOUR]
        exit_idx = exit_candidates[-1] if len(exit_candidates) > 0 else group.index[-1]
        exits.loc[exit_idx] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits