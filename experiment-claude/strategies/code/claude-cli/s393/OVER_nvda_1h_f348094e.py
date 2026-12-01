import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (10, 80, "int"),
    "vol_len": (5, 40, "int"),
    "vol_pct": (0.3, 1.0, "float"),
    "hold_open_bars": (1, 3, "int"),
}


def _session_position(df):
    """Posición (0-indexada) de cada barra dentro de su día de cotización.
    Se calcula con cumcount, que solo usa la barra actual y las anteriores
    del mismo día: no requiere conocer barras futuras."""
    day_key = pd.Series(df.index.date, index=df.index)
    return day_key.groupby(day_key).cumcount()


def indicators(df, sma_len, vol_len, vol_pct, hold_open_bars):
    close = df["close"]

    # Media móvil simple calculada solo con barras ya cerradas (incluye la actual, ya cerrada).
    sma = close.rolling(sma_len, min_periods=sma_len).mean()

    # Volatilidad realizada: desviación típica de retornos logarítmicos.
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len, min_periods=vol_len).std()

    # Percentil de la volatilidad actual dentro de las últimas 250 barras (causal:
    # la ventana rolling solo contiene la barra actual y barras pasadas).
    def _pct_rank(window):
        s = pd.Series(window)
        return s.rank(pct=True).iloc[-1]

    vol_rank = realized_vol.rolling(250, min_periods=250).apply(_pct_rank, raw=False)

    # Posición de la barra dentro del día (0 = primera barra, 6 = última de 7).
    pos_in_day = _session_position(df)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_rank
    out["pos_in_day"] = pos_in_day
    out["vol_pct_threshold"] = vol_pct
    return out


def generate_signals(df, sma_len, vol_len, vol_pct, hold_open_bars):
    close = df["close"]
    ind = indicators(df, sma_len, vol_len, vol_pct, hold_open_bars)

    pos_in_day = ind["pos_in_day"]
    bars_per_day = 7
    is_last_bar_of_day = pos_in_day == (bars_per_day - 1)

    trend_ok = close > ind["sma"]
    vol_ok = ind["vol_percentile"] <= vol_pct

    entries = (is_last_bar_of_day & trend_ok & vol_ok).fillna(False)
    entries = entries.astype(bool)

    # Salida incondicional: hold_open_bars barras después de la entrada (que
    # siempre ocurre en la última barra del día), cayendo así en la primera
    # o segunda barra de la sesión siguiente. shift(+n) es causal: solo usa
    # señales de entrada pasadas, nunca futuras.
    exits = entries.shift(hold_open_bars).fillna(False).astype(bool)

    return entries, exits