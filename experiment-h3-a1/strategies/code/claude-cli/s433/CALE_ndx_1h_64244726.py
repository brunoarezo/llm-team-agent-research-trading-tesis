import numpy as np
import pandas as pd
import math

# Hora de cierre de la sesión regular en la zona horaria del índice (NDX, ET).
# Es una constante de calendario fija, no se calcula a partir de los datos
# (evita cualquier agrupación por día que mire barras futuras del mismo día).
SESSION_CLOSE_HOUR = 16
THURSDAY = 3  # pandas: Monday=0 ... Sunday=6

PARAM_SPACE = {
    "entry_offset_bars": (0, 6, "int"),
    "hold_bars": (3, 24, "int"),
    "vol_lookback": (10, 300, "int"),
    "vol_max_pct": (0.5, 1.0, "float"),
}


def indicators(df, entry_offset_bars, hold_bars, vol_lookback, vol_max_pct):
    close = df["close"]

    # Retorno logarítmico barra a barra (solo usa el cierre actual y el previo).
    log_return = np.log(close / close.shift(1))

    # Volatilidad realizada: desvío estándar de los retornos en una ventana
    # causal de vol_lookback barras (solo pasado + barra actual).
    realized_vol = log_return.rolling(vol_lookback, min_periods=vol_lookback).std()

    # Percentil de esa volatilidad dentro de los últimos 500 valores: ventana
    # móvil causal (incluye únicamente observaciones hasta la barra actual,
    # nunca futuras). Dentro de la ventana, x[-1] es siempre el valor de la
    # barra en curso.
    window = 500

    def _trailing_pct_rank(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return float((valid <= last).mean())

    min_p = min(window, max(vol_lookback, 2))
    vol_percentile = realized_vol.rolling(window, min_periods=min_p).apply(
        _trailing_pct_rank, raw=True
    )

    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Distancia (en barras) a la hora de cierre de sesión, derivada únicamente
    # del propio timestamp de la barra actual, no de otras barras del día.
    bars_to_close = SESSION_CLOSE_HOUR - hour

    out = pd.DataFrame(
        {
            "log_return": log_return,
            "realized_vol": realized_vol,
            "vol_percentile": vol_percentile,
            "weekday": weekday.astype(float),
            "bars_to_close": bars_to_close.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_offset_bars, hold_bars, vol_lookback, vol_max_pct):
    ind = indicators(df, entry_offset_bars, hold_bars, vol_lookback, vol_max_pct)

    is_thursday = ind["weekday"] == THURSDAY
    is_anchor_bar = ind["bars_to_close"] == float(entry_offset_bars)
    vol_ok = ind["vol_percentile"] <= vol_max_pct

    entries = (is_thursday & is_anchor_bar & vol_ok).fillna(False)
    entries = entries.astype(bool)

    # Salida hold_bars barras después de la entrada: usar shift hacia
    # adelante (positivo) solo mira hacia el pasado respecto de la barra
    # actual, nunca hacia el futuro.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits