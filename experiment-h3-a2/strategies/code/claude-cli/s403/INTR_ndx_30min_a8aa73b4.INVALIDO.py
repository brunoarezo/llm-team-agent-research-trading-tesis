import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_inicio": (14, 19, "int"),
    "ventana_fin": (17, 22, "int"),
    "umbral_atr": (0.3, 1.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def _session_ids(df):
    # Identificador de sesion (fecha calendario) causal: no usa informacion futura.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, ventana_inicio, ventana_fin, umbral_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"].astype(float)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    date_id = _session_ids(df)

    in_window = (hour >= ventana_inicio) & (hour < ventana_fin)
    window_closed = hour >= ventana_fin

    bar_return = close.pct_change()

    # Media de volumen de la sesion, causal (expanding, solo pasado+presente).
    session_mean_vol = volume.groupby(date_id).transform(lambda s: s.expanding().mean())

    # Minimo de volumen dentro de la ventana horaria, acumulado de forma causal (cummin),
    # y propagado hacia adelante (ffill) una vez cerrada la ventana: en ese momento todas
    # las barras de la ventana ya ocurrieron, por lo que no hay informacion futura.
    vol_in_window = volume.where(in_window)
    vol_cummin_window = vol_in_window.groupby(date_id).cummin()
    session_min_vol = vol_cummin_window.groupby(date_id).ffill()

    is_min_bar = in_window & (volume == session_min_vol)
    low_bar_return_raw = bar_return.where(is_min_bar)
    low_activity_return = low_bar_return_raw.groupby(date_id).ffill()

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["session_mean_vol"] = session_mean_vol
    out["session_min_vol_window"] = session_min_vol
    out["low_activity_return"] = low_activity_return
    out["in_window"] = in_window.astype(float)
    out["window_closed"] = window_closed.astype(float)
    return out


def generate_signals(df, ventana_inicio, ventana_fin, umbral_atr, hold_bars):
    close = df["close"]
    volume = df["volume"].astype(float)

    ind = indicators(df, ventana_inicio, ventana_fin, umbral_atr, hold_bars)
    date_id = _session_ids(df)

    low_activity_return = ind["low_activity_return"]
    atr20 = ind["atr20"]
    window_closed = ind["window_closed"] > 0.5

    setup_active = (
        window_closed
        & low_activity_return.notna()
        & (low_activity_return < 0)
        & (low_activity_return.abs() > (umbral_atr * atr20))
        & atr20.notna()
    )

    session_mean_vol = ind["session_mean_vol"]
    volume_above_mean = volume > session_mean_vol

    candidate = setup_active & volume_above_mean

    # Disparo unico por sesion: solo la primera barra candidata de cada dia.
    first_hit_rank = candidate.groupby(date_id).cumsum()
    entries = candidate & (first_hit_rank == 1)
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras despues de la entrada (shift positivo = causal).
    exit_by_hold = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida por cierre de sesion regular: se detecta de forma causal al llegar la
    # primera barra de la sesion siguiente (date_id distinto del de la barra previa).
    new_session_start = date_id.ne(date_id.shift(1))
    new_session_start = new_session_start.fillna(False).astype(bool)

    exits = (exit_by_hold | new_session_start).fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits