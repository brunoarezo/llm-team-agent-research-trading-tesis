import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_comp": (5, 20, "int"),        # ventana reciente de compresion / ruptura
    "ratio_comp": (0.3, 0.9, "float"),  # umbral: TR reciente vs TR largo
    "n_long": (60, 150, "int"),      # ventana larga de referencia del TR
    "vol_mult": (0.8, 1.8, "float"), # exigencia de volumen de confirmacion
    "hold_max": (3, 15, "int"),      # barras maximas de tenencia
}


def indicators(df, n_comp, ratio_comp, n_long, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True Range clasico (usa solo datos hasta la barra actual)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Promedios de TR calculados SOLO con barras anteriores a la actual,
    # para no mezclar la propia barra de ruptura (de rango grande) en la
    # medida de compresion.
    tr_comp_avg = tr.shift(1).rolling(n_comp).mean()
    tr_long_avg = tr.shift(1).rolling(n_long).mean()

    compression_ratio = tr_comp_avg / tr_long_avg

    # Maximo de las n_comp barras ANTERIORES a la actual (excluye la propia
    # barra de senal, condicion clave para que la ruptura sea alcanzable).
    prior_high = high.shift(1).rolling(n_comp).max()

    # Volumen medio de las n_comp barras anteriores (excluye la barra actual).
    vol_avg_prior = volume.shift(1).rolling(n_comp).mean()

    bullish_close = (close > open_).astype(float)
    breakout_level_diff = close - prior_high
    volume_ratio = volume / (vol_mult * vol_avg_prior)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["tr_comp_avg"] = tr_comp_avg
    out["tr_long_avg"] = tr_long_avg
    out["compression_ratio"] = compression_ratio
    out["prior_high"] = prior_high
    out["breakout_level_diff"] = breakout_level_diff
    out["bullish_close"] = bullish_close
    out["vol_avg_prior"] = vol_avg_prior
    out["volume_ratio"] = volume_ratio

    return out


def generate_signals(df, n_comp, ratio_comp, n_long, vol_mult, hold_max):
    ind = indicators(df, n_comp, ratio_comp, n_long, vol_mult, hold_max)

    compression_ok = ind["compression_ratio"] < ratio_comp
    breakout_ok = (df["close"] > df["open"]) & (df["close"] > ind["prior_high"])
    volume_ok = df["volume"] > (vol_mult * ind["vol_avg_prior"])

    raw_signal = (compression_ok & breakout_ok & volume_ok).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    low_vals = df["low"].values
    raw_vals = raw_signal.values

    in_position = False
    entry_bar = -1
    stop_level = np.nan

    for i in range(n):
        was_in_position = in_position

        if in_position:
            bars_held = i - entry_bar
            if close_vals[i] < stop_level or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

        if (not was_in_position) and raw_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_bar = i
            stop_level = low_vals[i]  # minimo de la barra de senal (stop de invalidacion)

    return entries, exits