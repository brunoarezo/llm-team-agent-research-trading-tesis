import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),      # ventana del canal de ruptura (entrada)
    "n_vol": (5, 40, "int"),         # ventana de la volatilidad realizada
    "n_pct": (50, 300, "int"),       # ventana para el percentil de la volatilidad
    "umbral_pct": (0.4, 0.9, "float"),  # percentil máximo admitido para entrar
}


def _rolling_percentile_rank(vol, n_pct):
    """
    Percentil causal de vol[t] dentro de la ventana [t-n_pct+1, t].
    Solo usa información hasta la barra actual (incluida), nunca futura.
    """
    def _rank_last(window):
        last = window[-1]
        if np.isnan(last):
            return np.nan
        valid = window[~np.isnan(window)]
        if valid.size == 0:
            return np.nan
        return (valid <= last).mean()

    return vol.rolling(window=n_pct, min_periods=n_pct).apply(_rank_last, raw=True)


def indicators(df, n_canal, n_vol, n_pct, umbral_pct):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    vol = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    pct = _rolling_percentile_rank(vol, n_pct)

    n_salida = max(1, n_canal // 2)

    channel_high = close.rolling(window=n_canal, min_periods=n_canal).max()
    channel_low_exit = close.rolling(window=n_salida, min_periods=n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["pct"] = pct
    out["channel_high"] = channel_high
    out["channel_low_exit"] = channel_low_exit
    out["umbral_pct"] = umbral_pct
    return out


def generate_signals(df, n_canal, n_vol, n_pct, umbral_pct):
    ind = indicators(df, n_canal, n_vol, n_pct, umbral_pct)
    close = df["close"]

    breakout_up = close >= ind["channel_high"]
    vol_no_estres = ind["pct"] < umbral_pct

    entries = (breakout_up & vol_no_estres).fillna(False)

    breakdown_exit = close <= ind["channel_low_exit"]
    vol_estres_abierto = ind["pct"] > 0.95

    exits = (breakdown_exit | vol_estres_abierto).fillna(False)

    return entries, exits