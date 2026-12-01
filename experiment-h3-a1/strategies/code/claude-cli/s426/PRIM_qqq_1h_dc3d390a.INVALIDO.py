import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 300, "int"),
    "vol_len": (7, 60, "int"),
    "vol_pct_max": (0.3, 1.0, "float"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, ma_len, vol_len, vol_pct_max, hold_bars):
    close = df["close"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    # Percentil de la volatilidad actual respecto a su propia distribucion
    # de las ultimas 500 barras (incluyendo la actual), sin usar nada futuro.
    window_pct = 500

    def _last_pct_rank(x):
        x = x[~np.isnan(x)]
        if len(x) == 0:
            return np.nan
        last = x[-1]
        return float((x <= last).sum()) / float(len(x))

    vol_pct = vol.rolling(window=window_pct, min_periods=vol_len).apply(
        _last_pct_rank, raw=True
    )

    # Marca estructural de "ultima barra de la sesion regular": se basa
    # unicamente en la hora de la propia barra (horario de cierre de
    # mercado, conocido de antemano, no en barras futuras del dataframe).
    hour = df.index.hour
    is_last_bar_of_day = pd.Series(hour == 15, index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "log_ret": log_ret,
            "vol": vol,
            "vol_pct": vol_pct,
            "is_last_bar_of_day": is_last_bar_of_day.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, vol_len, vol_pct_max, hold_bars):
    ind = indicators(df, ma_len, vol_len, vol_pct_max, hold_bars)

    close = df["close"]
    ma = ind["ma"]
    vol_pct = ind["vol_pct"]
    is_last_bar_of_day = ind["is_last_bar_of_day"].astype(bool)

    cond_trend = close > ma
    cond_vol = vol_pct < vol_pct_max

    entries = (is_last_bar_of_day & cond_trend & cond_vol).fillna(False)
    entries = entries.astype(bool)

    # Salida al cierre de la barra que ocurre `hold_bars` barras despues de
    # la entrada (la primera barra de la sesion siguiente cuando hold_bars=1).
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits