import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# DAX 2h: asimetria del recorrido rechazado, contada solo sobre barras de
# sesion de contado (Xetra). Hora del broker = CET + 1 => barras de sesion
# "integras" dentro de Xetra (09:00-17:30 CET) son las que cierran a las
# horas de broker 10, 12, 14 y 16 (cubren CET 09:00-17:00).
# ---------------------------------------------------------------------------

SESSION_HOURS = (10, 12, 14, 16)   # horas de broker de barras de sesion (2h)
WINDOW = 12                        # barras de sesion en la ventana de W
MIN_HOLD = 6                       # tenencia minima en barras de sesion
EXIT_BAND = 0.45                   # banda muerta de salida por desaparicion

PARAM_SPACE = {
    "umbral_mecha": (0.3, 0.9, "float"),
    "hold_max": (6, 30, "int"),
}


def _session_mask(df):
    return df.index.hour.isin(SESSION_HOURS)


def indicators(df, umbral_mecha, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    mecha_inferior = np.minimum(open_, close) - low
    mecha_superior = high - np.maximum(open_, close)

    is_session = pd.Series(_session_mask(df), index=df.index)

    # Recuento del rechazo (mecha inferior > mecha superior), solo evaluado
    # sobre barras de sesion, y W calculado con ventana de WINDOW barras
    # de sesion consecutivas (nunca mezclando barras fuera de Xetra).
    cond_full = (mecha_inferior > mecha_superior)

    session_idx = df.index[is_session]
    cond_session = cond_full.loc[session_idx].astype(int)

    k_count_session = cond_session.rolling(window=WINDOW, min_periods=WINDOW).sum()
    w_session = k_count_session / WINDOW

    k_count = pd.Series(np.nan, index=df.index)
    w = pd.Series(np.nan, index=df.index)
    k_count.loc[session_idx] = k_count_session.values
    w.loc[session_idx] = w_session.values

    out = pd.DataFrame(index=df.index)
    out["is_session"] = is_session.astype(int)
    out["mecha_inferior"] = mecha_inferior
    out["mecha_superior"] = mecha_superior
    out["k_count"] = k_count
    out["W"] = w
    out["umbral_mecha"] = umbral_mecha
    out["hold_max"] = hold_max
    return out


def generate_signals(df, umbral_mecha, hold_max):
    ind = indicators(df, umbral_mecha, hold_max)
    w = ind["W"]
    is_session = ind["is_session"].astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_session_count = 0
    session_counter = 0

    session_idx = df.index[is_session]

    for ts in session_idx:
        session_counter += 1
        w_t = w.loc[ts]
        w_valid = not np.isnan(w_t)

        if not in_position:
            if w_valid and w_t >= umbral_mecha:
                entries.loc[ts] = True
                in_position = True
                entry_session_count = session_counter
        else:
            bars_held = session_counter - entry_session_count
            if bars_held >= MIN_HOLD:
                asimetria_desaparece = w_valid and (w_t < EXIT_BAND)
                plazo_agotado = bars_held >= hold_max
                if asimetria_desaparece or plazo_agotado:
                    exits.loc[ts] = True
                    in_position = False

    return entries, exits