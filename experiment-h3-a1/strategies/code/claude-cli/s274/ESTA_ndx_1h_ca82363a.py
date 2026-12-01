import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (10, 23, "int"),
    "hold_bars": (2, 15, "int"),
    "umbral_ret": (0.0, 3.0, "float"),
    "n_vol": (5, 60, "int"),
}


def _session_stats(df, hora_cierre, n_vol):
    """Calcula, de forma causal, el retorno de sesión en cada barra de
    cierre y la volatilidad histórica de esos retornos."""
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    is_close = hour == hora_cierre

    # Precio de cierre solo en las barras de cierre de sesión; NaN en el resto.
    close_at_close = df["close"].where(is_close)

    # Serie compacta (solo barras de cierre), en orden temporal: cada valor
    # usa exclusivamente el propio cierre y el cierre de sesión anterior,
    # nunca información futura.
    compact = close_at_close.dropna()
    session_ret_compact = compact.pct_change()
    vol_std_compact = session_ret_compact.rolling(n_vol, min_periods=n_vol).std()

    # Se reubican en el índice original, cada valor en su propia marca
    # temporal (sin desplazar hacia atrás ni usar datos futuros).
    session_ret = session_ret_compact.reindex(idx)
    vol_std = vol_std_compact.reindex(idx)

    # Relleno hacia adelante: solo propaga información ya conocida.
    session_ret_ffill = session_ret.ffill()
    vol_std_ffill = vol_std.ffill()

    return is_close, session_ret_ffill, vol_std_ffill


def indicators(df, hora_cierre, hold_bars, umbral_ret, n_vol):
    is_close, session_ret, vol_std = _session_stats(df, hora_cierre, n_vol)

    if umbral_ret == 0:
        threshold = pd.Series(0.0, index=df.index)
    else:
        threshold = -umbral_ret * vol_std

    z_score = session_ret / vol_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close.astype(float)
    out["session_return"] = session_ret
    out["vol_std_n"] = vol_std
    out["ret_threshold"] = threshold
    out["ret_zscore"] = z_score
    return out


def generate_signals(df, hora_cierre, hold_bars, umbral_ret, n_vol):
    ind = indicators(df, hora_cierre, hold_bars, umbral_ret, n_vol)

    is_close = ind["is_close_bar"] > 0.5
    session_ret = ind["session_return"]
    threshold = ind["ret_threshold"]

    condicion_bajista = session_ret < threshold
    entries = (is_close & condicion_bajista).fillna(False)

    # Salida puramente temporal: hold_bars barras disponibles después de
    # la entrada (desplazamiento hacia adelante, causal, nunca hacia atrás).
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits