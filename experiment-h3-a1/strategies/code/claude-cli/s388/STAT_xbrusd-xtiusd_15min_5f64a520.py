import numpy as np
import pandas as pd

PARAM_SPACE = {
    "win": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "hold_max": (10, 120, "int"),
    "session_start": (10, 16, "int"),
    "session_end": (14, 20, "int"),
}


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, win, entry_z, hold_max, session_start, session_end):
    df_a, df_b, idx = _align(df_a, df_b)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    dif = log_a - log_b

    mean = dif.rolling(window=win, min_periods=win).mean()
    std = dif.rolling(window=win, min_periods=win).std()
    z = (dif - mean) / std.replace(0.0, np.nan)

    hour = idx.hour
    if session_end > session_start:
        in_session = (hour >= session_start) & (hour < session_end)
    else:
        # ventana que cruza medianoche (no debería darse con rangos típicos,
        # pero se maneja por robustez)
        in_session = (hour >= session_start) | (hour < session_end)
    in_session = pd.Series(in_session, index=idx)

    out = pd.DataFrame(
        {
            "dif": dif,
            "mean": mean,
            "std": std,
            "z": z,
            "in_session": in_session,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, win, entry_z, hold_max, session_start, session_end):
    ind = indicators(df_a, df_b, win, entry_z, hold_max, session_start, session_end)
    idx = ind.index
    z = ind["z"]
    in_session = ind["in_session"]

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    sess_vals = in_session.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        sess_i = bool(sess_vals[i])
        valid_z = not np.isnan(zi)

        if pos == 0:
            if valid_z and sess_i:
                if zi < -entry_z:
                    pos = 1
                    bars_in_pos = 0
                    entradas_largo[i] = True
                elif zi > entry_z:
                    pos = -1
                    bars_in_pos = 0
                    entradas_corto[i] = True
        else:
            bars_in_pos += 1
            cruzo_cero = valid_z and (
                (pos == 1 and zi >= 0.0) or (pos == -1 and zi <= 0.0)
            )
            expiro = bars_in_pos >= hold_max

            if cruzo_cero or expiro:
                if pos == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                pos = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto