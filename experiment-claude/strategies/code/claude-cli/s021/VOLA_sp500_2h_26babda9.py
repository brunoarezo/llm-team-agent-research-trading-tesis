import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 30, "int"),
    "n_ranking": (30, 150, "int"),
    "p_bajo": (10.0, 40.0, "float"),
    "p_alto": (50.0, 90.0, "float"),
    "n_tend": (20, 120, "int"),
}


def _rolling_percentile_rank(series, window):
    def _pct(arr):
        last = arr[-1]
        return 100.0 * (arr <= last).sum() / len(arr)
    return series.rolling(window=window, min_periods=window).apply(_pct, raw=True)


def indicators(df, n_vol, n_ranking, p_bajo, p_alto, n_tend):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    vol_pct_rank = _rolling_percentile_rank(vol, n_ranking)

    umbral_bajo = vol.rolling(window=n_ranking, min_periods=n_ranking).quantile(p_bajo / 100.0)
    umbral_alto = vol.rolling(window=n_ranking, min_periods=n_ranking).quantile(p_alto / 100.0)

    media_tend = close.rolling(window=n_tend, min_periods=n_tend).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["vol_pct_rank"] = vol_pct_rank
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    out["media_tend"] = media_tend
    return out


def generate_signals(df, n_vol, n_ranking, p_bajo, p_alto, n_tend):
    ind = indicators(df, n_vol, n_ranking, p_bajo, p_alto, n_tend)
    close = df["close"]

    vol = ind["vol"]
    umbral_bajo = ind["umbral_bajo"]
    umbral_alto = ind["umbral_alto"]
    media_tend = ind["media_tend"]

    valid = vol.notna() & umbral_bajo.notna() & umbral_alto.notna() & media_tend.notna()

    entries = valid & (vol < umbral_bajo) & (close > media_tend)
    exits = valid & ((vol > umbral_alto) | (close < media_tend))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits