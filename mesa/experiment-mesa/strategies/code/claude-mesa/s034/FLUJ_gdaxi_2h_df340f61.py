import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "frac_concesion": (0.30, 0.60, "float"),
    "k_objetivo": (1.0, 1.6, "float"),
    "hold_max": (1, 5, "int"),
}

_SESSION_HOURS = (10, 12, 14, 16)


def _compute_blocks(df):
    """Para cada dia del broker, calcula las estadisticas del bloque de
    contado (horas 10,12,14,16) usando solo datos conocidos al cierre de la
    barra 16 de ese mismo dia. No usa informacion de dias/barras futuras."""
    hours = df.index.hour
    mask = np.isin(hours, _SESSION_HOURS)
    sub = df.loc[mask, ["open", "high", "low", "close", "volume"]].copy()
    if sub.empty:
        return {}
    sub["day"] = sub.index.date
    sub["hour"] = sub.index.hour

    blocks = {}
    for day, g in sub.groupby("day", sort=True):
        g = g.sort_index()
        if len(g) != 4:
            continue
        if list(g["hour"]) != list(_SESSION_HOURS):
            continue
        if (g["high"] <= g["low"]).any() or (g["volume"] <= 0).any():
            continue

        o10 = float(g["open"].iloc[0])
        lows = g["low"].to_numpy()
        highs = g["high"].to_numpy()
        L = float(lows.min())
        H = float(highs.max())
        rango = H - L
        if not (rango > 0):
            continue

        c16 = float(g["close"].iloc[3])
        i_min = int(np.argmin(lows))
        i_max = int(np.argmax(highs))
        ts16 = g.index[3]

        blocks[day] = {
            "o10": o10,
            "L": L,
            "H": H,
            "rango": rango,
            "c16": c16,
            "i_min": i_min,
            "i_max": i_max,
            "ts16": ts16,
        }
    return blocks


def indicators(df, frac_concesion, k_objetivo, hold_max):
    blocks = _compute_blocks(df)
    idx = df.index

    o10 = pd.Series(np.nan, index=idx)
    L = pd.Series(np.nan, index=idx)
    H = pd.Series(np.nan, index=idx)
    rango = pd.Series(np.nan, index=idx)
    c16 = pd.Series(np.nan, index=idx)
    i_min = pd.Series(np.nan, index=idx)
    i_max = pd.Series(np.nan, index=idx)
    frac_entry = pd.Series(np.nan, index=idx)
    half_level = pd.Series(np.nan, index=idx)
    target_level = pd.Series(np.nan, index=idx)

    for _, b in blocks.items():
        ts = b["ts16"]
        o10.loc[ts] = b["o10"]
        L.loc[ts] = b["L"]
        H.loc[ts] = b["H"]
        rango.loc[ts] = b["rango"]
        c16.loc[ts] = b["c16"]
        i_min.loc[ts] = b["i_min"]
        i_max.loc[ts] = b["i_max"]
        frac_entry.loc[ts] = (b["o10"] - b["L"]) / b["rango"]
        half_level.loc[ts] = b["L"] + 0.5 * b["rango"]
        # hold_max no aporta un valor continuo propio: solo limita la
        # cantidad de barras de sesion que puede durar la salida.
        target_level.loc[ts] = b["L"] + k_objetivo * b["rango"]

    out = pd.DataFrame(
        {
            "o10": o10,
            "L": L,
            "H": H,
            "rango": rango,
            "c16": c16,
            "i_min": i_min,
            "i_max": i_max,
            "frac_entry": frac_entry,
            "half_level": half_level,
            "target_level": target_level,
        },
        index=idx,
    )
    return out


def generate_signals(df, frac_concesion, k_objetivo, hold_max):
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    blocks = _compute_blocks(df)
    if not blocks:
        return entries, exits

    hold_max_int = int(round(hold_max))
    if hold_max_int < 1:
        hold_max_int = 1

    # Marca que dias cumplen la triple condicion de entrada, usando SOLO
    # los datos del propio bloque de ese dia (conocidos al cierre de la
    # barra 16).
    entry_ok = {}
    for day, b in blocks.items():
        cond1 = b["i_min"] < b["i_max"]
        cond2 = b["c16"] >= (b["L"] + 0.5 * b["rango"])
        cond3 = ((b["o10"] - b["L"]) / b["rango"]) >= frac_concesion
        entry_ok[day] = bool(cond1 and cond2 and cond3)

    ts16_by_day = {day: b["ts16"] for day, b in blocks.items()}

    hours = df.index.hour
    session_mask = np.isin(hours, _SESSION_HOURS)
    session_index = df.index[session_mask]

    close_vals = df["close"]

    in_position = False
    entry_L = 0.0
    entry_rango = 0.0
    bars_held = 0

    for ts in session_index:
        was_in_position = in_position

        if was_in_position:
            bars_held += 1
            target = entry_L + k_objetivo * entry_rango
            cur_close = close_vals.at[ts]
            if cur_close >= target or bars_held >= hold_max_int:
                exits.loc[ts] = True
                in_position = False
                entry_L = 0.0
                entry_rango = 0.0
                bars_held = 0

        if not was_in_position:
            day = ts.date()
            ts16 = ts16_by_day.get(day)
            if ts16 is not None and ts == ts16 and entry_ok.get(day, False):
                entries.loc[ts] = True
                in_position = True
                entry_L = blocks[day]["L"]
                entry_rango = blocks[day]["rango"]
                bars_held = 0

    return entries, exits