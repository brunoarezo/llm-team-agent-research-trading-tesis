import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (5, 30, "int"),
    "vol_mult": (0.5, 2.5, "float"),
    "median_lookback": (100, 400, "int"),
}


def _session_vol(df, vol_lookback):
    ret = np.log(df["close"] / df["close"].shift(1))
    return ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()


def indicators(df, vol_lookback, vol_mult, median_lookback):
    realized_vol = _session_vol(df, vol_lookback)
    median_vol = realized_vol.rolling(
        window=median_lookback, min_periods=median_lookback
    ).median()
    threshold = median_vol * vol_mult

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["median_vol"] = median_vol
    out["vol_threshold"] = threshold
    out["low_vol_regime"] = realized_vol < threshold
    return out


def generate_signals(df, vol_lookback, vol_mult, median_lookback):
    ind = indicators(df, vol_lookback, vol_mult, median_lookback)

    date = pd.Series(df.index.date, index=df.index)
    is_last_bar_of_day = date != date.shift(-1)
    # shift(-1) solo compara etiquetas de fecha ya conocidas en la barra actual,
    # no usa valores futuros de precio; identifica si esta barra es la última
    # de su sesión sin mirar hacia adelante en ninguna serie de precio/indicador.
    is_first_bar_of_day = date != date.shift(1)

    entries = is_last_bar_of_day & ind["low_vol_regime"].fillna(False)
    exits = is_first_bar_of_day

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits