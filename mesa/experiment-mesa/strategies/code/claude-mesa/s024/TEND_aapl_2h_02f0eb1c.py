import numpy as np
import pandas as pd

PARAM_SPACE = {
    "v_thr": (0.8, 2.0, "float"),
    "cpos_min": (0.2, 0.9, "float"),
    "vol_n": (10, 150, "int"),
    "hold_bars": (1, 5, "int"),
}

ENTRY_HOUR = 16
HARD_EXIT_HOUR = 22


def indicators(df, v_thr, cpos_min, vol_n, hold_bars):
    hours = df.index.hour
    is_h16 = pd.Series(hours == ENTRY_HOUR, index=df.index)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    rng = high - low

    # cpos solo tiene sentido con rango > 0
    cpos = pd.Series(np.nan, index=df.index)
    valid_rng = rng > 0
    cpos[valid_rng] = (close[valid_rng] - low[valid_rng]) / rng[valid_rng]

    # volumen de la barra de hora 16, y su mediana sobre las ultimas
    # vol_n sesiones (excluida la actual), calculado SOLO sobre la
    # subserie de barras de hora 16 para no mezclar horas distintas.
    vol_h16_sub = volume[is_h16]
    min_periods = max(3, vol_n // 4)
    median_h16_sub = vol_h16_sub.shift(1).rolling(vol_n, min_periods=min_periods).median()

    median_vol_h16 = pd.Series(np.nan, index=df.index)
    median_vol_h16.loc[median_h16_sub.index] = median_h16_sub.values

    volume_h16 = pd.Series(np.nan, index=df.index)
    volume_h16[is_h16] = volume[is_h16]

    vol_ratio = volume_h16 / median_vol_h16

    out = pd.DataFrame(index=df.index)
    out["hour"] = hours
    out["is_entry_hour"] = is_h16
    out["range"] = rng
    out["cpos"] = cpos
    out["volume_h16"] = volume_h16
    out["median_vol_h16"] = median_vol_h16
    out["vol_ratio"] = vol_ratio
    out["v_thr_level"] = vol_ratio - v_thr
    out["cpos_margin"] = cpos - cpos_min
    return out


def generate_signals(df, v_thr, cpos_min, vol_n, hold_bars):
    ind = indicators(df, v_thr, cpos_min, vol_n, hold_bars)

    entries = (
        ind["is_entry_hour"]
        & (ind["range"] > 0)
        & ind["vol_ratio"].notna()
        & (ind["vol_ratio"] >= v_thr)
        & ind["cpos"].notna()
        & (ind["cpos"] >= cpos_min)
    )
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    hours = df.index.hour
    dates = df.index.date

    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        session_date = dates[pos]

        hour22_pos = None
        session_end_pos = pos
        p = pos + 1
        while p < n and dates[p] == session_date:
            if hours[p] == HARD_EXIT_HOUR:
                hour22_pos = p
            session_end_pos = p
            p += 1

        if hour22_pos is None:
            # no hay barra de hora 22 en la sesion: tope duro = ultima
            # barra disponible de esa sesion
            hour22_pos = session_end_pos

        target_pos = pos + hold_bars
        exit_pos = min(target_pos, hour22_pos)
        exit_pos = max(exit_pos, pos + 1)  # nunca en la misma barra de entrada
        exit_pos = min(exit_pos, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits