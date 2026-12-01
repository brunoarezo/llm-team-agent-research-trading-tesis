import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 6, "int"),
    "drop_pct": (1.0, 6.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "vol_window": (24, 200, "int"),
    "ma_exit": (5, 40, "int"),
}


def indicators(df, drop_bars, drop_pct, vol_mult, vol_window, ma_exit):
    close = df["close"]
    volume = df["volume"]

    # Retorno acumulado de las ultimas drop_bars barras ya cerradas,
    # medido respecto a la barra actual (sin usar datos futuros).
    cum_return_pct = close.pct_change(periods=drop_bars) * 100.0

    # Mediana de volumen de las ultimas vol_window barras (excluyendo la actual
    # para no usar su propio valor como referencia de "norma"), y volumen
    # relativo de la barra actual respecto a esa norma.
    vol_median = volume.shift(1).rolling(window=vol_window, min_periods=vol_window).median()
    vol_ratio = volume / vol_median

    ma_exit_line = close.rolling(window=ma_exit, min_periods=ma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["cum_return_pct"] = cum_return_pct
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["ma_exit"] = ma_exit_line
    return out


def generate_signals(df, drop_bars, drop_pct, vol_mult, vol_window, ma_exit):
    ind = indicators(df, drop_bars, drop_pct, vol_mult, vol_window, ma_exit)
    close = df["close"]

    cond_drop = ind["cum_return_pct"] < -drop_pct
    cond_vol = ind["vol_ratio"] > vol_mult

    entries = (cond_drop & cond_vol).fillna(False)

    recovered = close >= ind["ma_exit"]
    exits = recovered.fillna(False)

    return entries, exits