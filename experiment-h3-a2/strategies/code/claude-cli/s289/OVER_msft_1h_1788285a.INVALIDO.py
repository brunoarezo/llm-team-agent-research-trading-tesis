import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_max": (-0.03, 0.03, "float"),      # techo de retorno intradía "hasta la barra previa" para no comprar euforia
    "vol_pct": (0.50, 0.95, "float"),       # percentil mínimo de volumen (misma hora) exigido en la penúltima barra
    "vol_lookback": (20, 120, "int"),       # nº de sesiones históricas usadas para el percentil de volumen
    "hold_bars": (1, 5, "int"),             # nº de barras de la sesión siguiente que se mantiene la posición
}

# Estructura horaria fija de la sesión regular de EE.UU. (9:30-16:00 ET, barras de 1h):
# barra 1 cierra ~10:00 ... barra 7 (última) cierra ~16:00. Esto es conocimiento de
# calendario, no una estadística calculada sobre la serie -> no es look-ahead.
_CLOSE_HOUR = 16     # barra que cierra la sesión regular (última barra del día)
_PRECLOSE_HOUR = 15  # barra inmediatamente anterior a la de cierre


def _rolling_pct_rank_on_mask(series, mask, window):
    """Percentil (0-1) del valor actual dentro de una ventana de los últimos `window`
    valores de `series` observados en las filas donde `mask` es True, usando solo
    valores ya conocidos (ventana móvil hacia atrás, incluyendo el propio valor actual)."""
    sub = series.where(mask).dropna()
    ranks = sub.rolling(window, min_periods=1).apply(
        lambda w: (w <= w[-1]).sum() / len(w), raw=True
    )
    out = pd.Series(np.nan, index=series.index)
    out.loc[sub.index] = ranks.values
    return out


def _build_features(df, vol_lookback):
    hour = df.index.hour
    date = df.index.normalize()

    is_close_bar = pd.Series(hour == _CLOSE_HOUR, index=df.index)
    is_preclose_bar = pd.Series(hour == _PRECLOSE_HOUR, index=df.index)

    # Open de la primera barra de cada sesión: siempre ocurre antes (en el tiempo) que
    # cualquier otra barra de ese mismo día, por lo que en la barra de cierre ya es dato
    # pasado conocido (no usa filas futuras).
    session_open = df.groupby(date)["open"].transform("first")

    # Valores de la barra INMEDIATAMENTE ANTERIOR (ya cerrada) mediante shift(1) puro.
    prev_close = df["close"].shift(1)

    # Retorno de la sesión hasta la barra anterior a la actual (penúltima barra del día
    # cuando estamos evaluando la barra de cierre).
    ret_session_prev_bar = prev_close / session_open - 1.0

    # Percentil de volumen de la barra "pre-cierre", comparado solo contra pre-cierres
    # pasados (ventana móvil hacia atrás). Luego se traslada (shift(1) fila a fila) a la
    # barra de cierre siguiente, que es la que decide -> sigue siendo información pasada.
    preclose_vol_pct = _rolling_pct_rank_on_mask(df["volume"], is_preclose_bar, vol_lookback)
    vol_percentile_rank = preclose_vol_pct.shift(1)

    return (
        is_close_bar.astype(float),
        is_preclose_bar.astype(float),
        ret_session_prev_bar,
        vol_percentile_rank,
    )


def indicators(df, ret_max, vol_pct, vol_lookback, hold_bars):
    is_close_bar, is_preclose_bar, ret_session_prev_bar, vol_percentile_rank = _build_features(
        df, vol_lookback
    )

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close_bar
    out["is_preclose_bar"] = is_preclose_bar
    out["ret_session_prev_bar"] = ret_session_prev_bar
    out["vol_percentile_rank"] = vol_percentile_rank
    out["ret_max"] = ret_max
    out["vol_pct"] = vol_pct
    return out


def generate_signals(df, ret_max, vol_pct, vol_lookback, hold_bars):
    is_close_bar, is_preclose_bar, ret_session_prev_bar, vol_percentile_rank = _build_features(
        df, vol_lookback
    )

    cond_ret = ret_session_prev_bar < ret_max
    cond_vol = vol_percentile_rank > vol_pct

    entries = (is_close_bar.astype(bool) & cond_ret.fillna(False) & cond_vol.fillna(False))
    entries = entries.fillna(False)

    # Salida: hold_bars barras (ya transcurridas, hacia atrás) después de la entrada.
    # Como las barras están indexadas en orden temporal continuo dentro de la sesión
    # regular, "hace hold_bars barras hubo una entrada" identifica exactamente el cierre
    # de la barra número hold_bars de la sesión siguiente. shift positivo = solo pasado.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits