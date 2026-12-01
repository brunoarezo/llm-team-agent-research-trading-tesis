import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Prima overnight del Nasdaq (ndx, 1h): compra en el cierre de la sesión de
# contado tras una sesión débil (retorno intradía negativo y por debajo del
# percentil p de las N sesiones previas) y salida sin excepción en la
# reapertura siguiente.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),        # nº de sesiones previas para el percentil
    "percentil_debil": (5.0, 40.0, "float"),  # percentil que define "sesión débil"
    "hora_apertura": (7, 11, "int"),      # hora aproximada de apertura de contado
    "hora_cierre": (14, 18, "int"),       # hora aproximada de cierre de contado
}


def indicators(df, n_sesiones, percentil_debil, hora_apertura, hora_cierre):
    idx = df.index

    open_mask = (idx.hour == hora_apertura)
    close_mask = (idx.hour == hora_cierre)

    # Precio de apertura de la sesión de contado, mantenido causalmente
    # (ffill) hasta que llega la barra de cierre del mismo día.
    session_open = df["open"].where(open_mask).ffill()

    # Retorno de la sesión de contado, calculado únicamente en la barra de
    # cierre y solo cuando ya se conoce el precio de apertura de ese mismo día.
    session_return = pd.Series(np.nan, index=idx)
    valid_close = close_mask & session_open.notna()
    session_return.loc[valid_close] = (
        df.loc[valid_close, "close"] / session_open.loc[valid_close] - 1.0
    )

    # Serie compacta con un único valor por sesión (solo barras de cierre),
    # en orden cronológico -> permite construir el percentil rodante SIN
    # usar la sesión actual (shift(1) antes del rolling).
    daily_ret = session_return[close_mask].dropna()
    q = percentil_debil / 100.0
    threshold_daily = (
        daily_ret.shift(1)
        .rolling(window=n_sesiones, min_periods=n_sesiones)
        .quantile(q)
    )
    threshold = threshold_daily.reindex(idx)

    out = pd.DataFrame(index=idx)
    out["session_open"] = session_open
    out["session_return"] = session_return
    out["threshold_debil"] = threshold
    out["is_close_bar"] = close_mask.astype(int)
    out["is_open_bar"] = open_mask.astype(int)
    return out


def generate_signals(df, n_sesiones, percentil_debil, hora_apertura, hora_cierre):
    ind = indicators(df, n_sesiones, percentil_debil, hora_apertura, hora_cierre)

    close_bar = ind["is_close_bar"] == 1
    open_bar = ind["is_open_bar"] == 1

    # session_return / threshold_debil son NaN fuera de la barra de cierre;
    # las comparaciones numéricas con NaN devuelven False (no propagan NaN),
    # así que no hacen falta rellenos adicionales.
    sesion_negativa = ind["session_return"] < 0.0
    sesion_debil = ind["session_return"] < ind["threshold_debil"]

    entries = close_bar & sesion_negativa & sesion_debil
    exits = open_bar

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits