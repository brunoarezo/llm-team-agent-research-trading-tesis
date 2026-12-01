import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (15, 22, "int"),
    "factor_vol": (0.8, 2.0, "float"),
    "hold_bars": (1, 10, "int"),
    "cuartil": (0.1, 0.5, "float"),
}


def _session_id(df):
    # Una sesión = un día calendario (datos horarios del contado americano).
    day = df.index.normalize()
    return day.to_series(index=df.index).ne(day.to_series(index=df.index).shift(1)).cumsum()


def indicators(df, hora_cierre, factor_vol, hold_bars, cuartil):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sess_id = _session_id(df)

    # Apertura de la sesión en curso (conocida desde la primera barra de la sesión).
    session_open = df.groupby(sess_id)["open"].transform("first")
    cum_return = close / session_open - 1.0

    # Rango expandido de la sesión en curso (solo usa barras ya vistas -> causal).
    session_high_exp = high.groupby(sess_id).cummax()
    session_low_exp = low.groupby(sess_id).cummin()
    denom = (session_high_exp - session_low_exp).replace(0.0, np.nan)
    range_quartile_pos = (close - session_low_exp) / denom

    # Volumen relativo: media de las ultimas 20 barras a la MISMA hora, sin incluir la barra actual.
    hour = df.index.hour
    vol_same_hour_avg = (
        volume.groupby(hour)
        .transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    )
    volume_ratio = volume / vol_same_hour_avg

    # Maximo de la sesion PREVIA (sesion ya cerrada por completo), mapeado a la sesion actual.
    session_high_final = high.groupby(sess_id).transform("max")
    sess_high_by_id = session_high_final.groupby(sess_id).first()
    prev_sess_high_by_id = sess_high_by_id.shift(1)
    prev_session_high = sess_id.map(prev_sess_high_by_id)

    out = pd.DataFrame(index=df.index)
    out["cum_return"] = cum_return
    out["range_quartile_pos"] = range_quartile_pos
    out["volume_ratio"] = volume_ratio
    out["prev_session_high"] = prev_session_high
    out["is_close_hour"] = (hour == hora_cierre).astype(int)
    return out


def generate_signals(df, hora_cierre, factor_vol, hold_bars, cuartil):
    ind = indicators(df, hora_cierre, factor_vol, hold_bars, cuartil)

    hour = df.index.hour
    is_close_bar = hour == hora_cierre

    # Condiciones evaluadas sobre la BARRA PREVIA a la barra de cierre.
    prev_cum_return = ind["cum_return"].shift(1)
    prev_range_pos = ind["range_quartile_pos"].shift(1)
    prev_vol_ratio = ind["volume_ratio"].shift(1)

    cond_distribucion = prev_cum_return < 0.0
    cond_cuartil_bajo = prev_range_pos <= cuartil
    cond_volumen = prev_vol_ratio >= factor_vol

    entries = is_close_bar & cond_distribucion & cond_cuartil_bajo & cond_volumen
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras despues de cada entrada.
    exits_time = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida anticipada: el precio supera el maximo de la sesion previa.
    exits_price = (df["close"] > ind["prev_session_high"]).fillna(False).astype(bool)

    exits = (exits_time | exits_price).astype(bool)

    return entries, exits