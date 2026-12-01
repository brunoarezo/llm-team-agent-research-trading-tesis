import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_max": (0.15, 0.60, "float"),
    "n_salida": (2, 20, "int"),
}


def _session_components(df):
    idx = df.index
    day_id = pd.Series(idx.date, index=idx)

    day_high_cum = df["high"].groupby(day_id).cummax()
    day_low_cum = df["low"].groupby(day_id).cummin()
    day_range = (day_high_cum - day_low_cum).replace(0.0, np.nan)

    pos_in_range = (df["close"] - day_low_cum) / day_range

    # Barra que contiene o termina en el cierre de contado (16:00 ET), robusto
    # a si el índice etiqueta el inicio (15:30) o el fin (16:00) de la barra.
    session_close_mask = pd.Series(
        ((idx.hour == 15) & (idx.minute == 30)) | ((idx.hour == 16) & (idx.minute == 0)),
        index=idx,
    )

    session_close_price = df["close"].where(session_close_mask)
    known_closes = session_close_price.dropna()
    prev_session_close = known_closes.shift(1).reindex(df.index)

    day_return = session_close_price / prev_session_close - 1.0

    return day_high_cum, day_low_cum, pos_in_range, session_close_mask, day_return


def indicators(df, pos_max, n_salida):
    day_high_cum, day_low_cum, pos_in_range, session_close_mask, day_return = _session_components(df)

    out = pd.DataFrame(index=df.index)
    out["day_high_cum"] = day_high_cum
    out["day_low_cum"] = day_low_cum
    out["pos_in_range"] = pos_in_range
    out["session_close_flag"] = session_close_mask.astype(float)
    out["day_return"] = day_return
    return out


def generate_signals(df, pos_max, n_salida):
    day_high_cum, day_low_cum, pos_in_range, session_close_mask, day_return = _session_components(df)

    pos_ok = pos_in_range < pos_max
    ret_ok = day_return < 0.0
    signal = (session_close_mask & pos_ok & ret_ok).fillna(False).to_numpy(dtype=bool)

    high_final = day_high_cum.to_numpy(dtype=float)
    low_final = day_low_cum.to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    midpoint = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if close[i] > midpoint or bars_since_entry >= n_salida:
                exits[i] = True
                in_position = False

        if (not in_position) and signal[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            midpoint = (high_final[i] + low_final[i]) / 2.0

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s