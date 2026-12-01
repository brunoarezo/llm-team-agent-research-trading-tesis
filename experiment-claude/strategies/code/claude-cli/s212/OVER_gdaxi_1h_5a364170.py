import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "atr_mult": (0.3, 3.0, "float"),
    "decile_frac": (0.05, 0.45, "float"),
    "stop_atr": (0.5, 5.0, "float"),
}


def _base_frame(df, atr_n, atr_mult, decile_frac, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- True range y ATR calculada solo con barras hasta la anterior ---
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_now = true_range.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr_now.shift(1)  # ATR conocida ANTES de la barra actual

    # --- Sesión europea: hora fija, calibrada UNA sola vez a partir del
    #     rango horario que presenta el propio índice de tiempo (no es un
    #     parámetro libre ni usa datos futuros de precio: son metadatos de
    #     calendario, conocidos de antemano en producción). ---
    hours = df.index.hour
    first_hour = int(hours.min())
    last_hour = int(hours.max())
    is_session_last = pd.Series(hours == last_hour, index=df.index)
    is_session_first = pd.Series(hours == first_hour, index=df.index)

    # --- Rango de la sesión ya transcurrida (solo barra actual y previas
    #     del mismo día, sin mirar al futuro) ---
    day = df.index.floor("D")
    day_high = high.groupby(day).cummax()
    day_low = low.groupby(day).cummin()
    day_range = (day_high - day_low).replace(0.0, np.nan)
    pos_in_range = (close - day_low) / day_range

    # --- Nivel hipotético de stop desde el cierre de la barra ---
    stop_level = close - stop_atr * atr_prev

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_prev"] = atr_prev
    out["day_high"] = day_high
    out["day_low"] = day_low
    out["pos_in_range"] = pos_in_range
    out["stop_level"] = stop_level
    out["is_session_last"] = is_session_last
    out["is_session_first"] = is_session_first
    return out, dict(
        atr_mult=atr_mult,
        decile_frac=decile_frac,
    )


def indicators(df, atr_n, atr_mult, decile_frac, stop_atr):
    out, _ = _base_frame(df, atr_n, atr_mult, decile_frac, stop_atr)
    return out


def generate_signals(df, atr_n, atr_mult, decile_frac, stop_atr):
    ind, extra = _base_frame(df, atr_n, atr_mult, decile_frac, stop_atr)

    atr_mult = extra["atr_mult"]
    decile_frac = extra["decile_frac"]

    cond_range_contenido = ind["true_range"] < (atr_mult * ind["atr_prev"])
    cond_cierre_central = (ind["pos_in_range"] >= decile_frac) & (
        ind["pos_in_range"] <= (1.0 - decile_frac)
    )
    # stop_atr filtra la ENTRADA: solo se opera si el nivel hipotético de
    # stop queda por debajo del mínimo ya realizado en la sesión, es decir,
    # si el propio rango del día de hoy no habría disparado ya ese stop.
    # Esto liga stop_atr directamente a qué barras generan entrada: un
    # stop_atr mayor relaja el filtro (nivel de stop más bajo) y uno menor
    # lo endurece, cambiando el conjunto de entradas.
    cond_stop_con_margen = ind["stop_level"] < ind["day_low"]

    valid = (
        ind["atr_prev"].notna()
        & ind["pos_in_range"].notna()
        & ind["stop_level"].notna()
    )

    entries = (
        ind["is_session_last"]
        & cond_range_contenido
        & cond_cierre_central
        & cond_stop_con_margen
        & valid
    ).fillna(False)

    # Salida fija en la primera barra de la sesión europea siguiente
    # (hold de una barra de reapertura), evitando que coincida con la
    # propia barra de entrada en el caso degenerado de una sesión de
    # una sola barra.
    exits = (ind["is_session_first"] & (~entries)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits