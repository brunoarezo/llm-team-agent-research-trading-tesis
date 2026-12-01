import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "rango_mult": (1.2, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "quartil_close": (0.1, 0.4, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, atr_len, rango_mult, vol_mult, quartil_close, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_media = rango.rolling(atr_len).mean()
    rango_ratio = rango / rango_media

    vol_media = volume.rolling(atr_len).mean()
    vol_ratio = volume / vol_media

    rango_close = rango.replace(0, np.nan)
    pos_close = (close - low) / rango_close

    capitulacion = (
        (rango_ratio > rango_mult)
        & (pos_close < quartil_close)
        & (vol_ratio > vol_mult)
    )

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_media"] = rango_media
    out["rango_ratio"] = rango_ratio
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["pos_close"] = pos_close
    out["capitulacion"] = capitulacion.astype(float)
    out["high_capitulacion"] = high.where(capitulacion)
    return out


def generate_signals(df, atr_len, rango_mult, vol_mult, quartil_close, hold_bars):
    ind = indicators(df, atr_len, rango_mult, vol_mult, quartil_close, hold_bars)

    capitulacion_prev = ind["capitulacion"].shift(1).fillna(0).astype(bool)
    entries = capitulacion_prev

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high_capit_level = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    high_prev_capit_arr = df["high"].to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            condicion_recuperacion = close_arr[i] > high_capit_level
            condicion_tiempo = bars_in_trade >= hold_bars
            if condicion_recuperacion or condicion_tiempo:
                exits.iloc[i] = True
                in_position = False
                high_capit_level = np.nan
                bars_in_trade = 0
        elif entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            high_capit_level = high_prev_capit_arr[i - 1] if i > 0 else np.nan

    return entries, exits