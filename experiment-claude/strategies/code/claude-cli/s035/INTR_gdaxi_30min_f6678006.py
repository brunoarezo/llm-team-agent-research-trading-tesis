import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_retro": (5, 30, "int"),
    "n_vol": (5, 40, "int"),
    "v_ratio": (0.3, 1.0, "float"),
    "n_tend": (10, 80, "int"),
}


def _avg_vol_same_slot(df, n_vol):
    """Media de volumen de tics de las últimas n_vol barras en la MISMA franja
    horaria (mismo hour:minute del día), usando solo observaciones previas
    (shift(1) antes del rolling), sin mirar al futuro."""
    time_of_day = df.index.time
    vol = df["volume"]
    grouped = vol.groupby(time_of_day)
    min_periods = max(3, n_vol // 2)
    avg = grouped.transform(
        lambda s: s.shift(1).rolling(n_vol, min_periods=min_periods).mean()
    )
    return avg


def indicators(df, n_retro, n_vol, v_ratio, n_tend):
    close = df["close"]

    # Mínimo/máximo de las últimas n_retro barras cerradas (incluye la actual,
    # solo mira hacia atrás: rolling trailing por defecto)
    rolling_min_close = close.rolling(n_retro, min_periods=n_retro).min()
    rolling_max_close = close.rolling(n_retro, min_periods=n_retro).max()

    # Tendencia de fondo
    trend_ma = close.rolling(n_tend, min_periods=max(3, n_tend // 2)).mean()

    # Actividad (volumen de tics) relativa a la misma franja horaria
    avg_vol_tod = _avg_vol_same_slot(df, n_vol)
    vol_ratio = df["volume"] / avg_vol_tod.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "rolling_min_close": rolling_min_close,
            "rolling_max_close": rolling_max_close,
            "trend_ma": trend_ma,
            "avg_vol_tod": avg_vol_tod,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_retro, n_vol, v_ratio, n_tend):
    ind = indicators(df, n_retro, n_vol, v_ratio, n_tend)
    close = df["close"]
    idx = df.index

    # (a) el cierre actual es el mínimo de las últimas n_retro barras
    #     (uso <= en vez de == para evitar problemas de precisión float;
    #      matemáticamente equivale a la igualdad porque el cierre actual
    #      forma parte de la ventana sobre la que se calculó el mínimo)
    is_pullback_low = close <= ind["rolling_min_close"]

    # (b) volumen de tics bajo respecto a su propia franja horaria
    is_low_activity = ind["vol_ratio"] < v_ratio

    # (c) estructura de fondo no rota: cierre por encima de su media
    is_uptrend = close > ind["trend_ma"]

    # Ventana horaria de evaluación: sesión europea, barras ya cerradas
    hour = idx.hour
    in_european_window = (hour >= 8) & (hour < 14)

    entries = in_european_window & is_pullback_low & is_low_activity & is_uptrend
    entries = entries.fillna(False).astype(bool)

    # Salida por objetivo: ruptura del máximo de las n_retro barras previas
    # al retroceso (recalculado barra a barra, sin usar información futura)
    target_hit = close > ind["rolling_max_close"]

    # Salida por tiempo: primera barra que cierra después de las 15:00 UTC
    # (inicio de sesión americana) y todas las siguientes del mismo día,
    # lo que garantiza además que no se mantiene la posición overnight.
    time_exit = hour >= 15

    exits = target_hit | time_exit
    exits = exits.fillna(False).astype(bool)

    return entries, exits