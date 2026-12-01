import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (12, 120, "int"),
    "ref_window": (500, 2000, "int"),
    "entry_quantile": (0.3, 0.6, "float"),
    "exit_quantile": (0.6, 0.9, "float"),
    "trend_window": (100, 400, "int"),
}


def indicators(df, vol_window, ref_window, entry_quantile, exit_quantile, trend_window):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada anualizada sobre vol_window barras (1h -> ~6000 barras/año)
    bars_per_year = 24 * 365
    rv = log_ret.rolling(window=vol_window, min_periods=vol_window).std() * math.sqrt(bars_per_year)

    # Cuantiles rodantes de rv usando solo información pasada (se excluye la barra actual
    # desplazando la serie de referencia un periodo hacia atrás antes de calcular el cuantil).
    rv_hist = rv.shift(1)
    q_in = rv_hist.rolling(window=ref_window, min_periods=ref_window).quantile(entry_quantile)
    q_out = rv_hist.rolling(window=ref_window, min_periods=ref_window).quantile(exit_quantile)

    sma_trend = close.rolling(window=trend_window, min_periods=trend_window).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["q_in"] = q_in
    out["q_out"] = q_out
    out["sma_trend"] = sma_trend
    out["trend_up"] = close > sma_trend
    out["low_vol_regime"] = rv <= q_in
    out["high_vol_regime"] = rv >= q_out

    return out


def generate_signals(df, vol_window, ref_window, entry_quantile, exit_quantile, trend_window):
    ind = indicators(df, vol_window, ref_window, entry_quantile, exit_quantile, trend_window)

    valid = ind["rv"].notna() & ind["q_in"].notna() & ind["q_out"].notna() & ind["sma_trend"].notna()

    entries = valid & ind["low_vol_regime"] & ind["trend_up"]
    exits = valid & (ind["high_vol_regime"] | (~ind["trend_up"]))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits