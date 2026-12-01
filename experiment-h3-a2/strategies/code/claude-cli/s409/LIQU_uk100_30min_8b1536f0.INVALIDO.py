import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 18, "int"),
    "caida_min": (0.0008, 0.0060, "float"),
    "vol_mult": (0.5, 1.5, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, hora_cierre, caida_min, vol_mult, hold_bars):
    hour = df.index.hour
    minute = df.index.minute

    # Barra de cierre de contado: la barra que arranca exactamente en hora_cierre:00
    is_close_bar = pd.Series((hour == hora_cierre) & (minute == 0), index=df.index)

    ret = df["close"].pct_change()

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng

    # Media de volumen de las últimas 50 barras "equivalentes" (mismo horario de cierre),
    # excluyendo la barra actual para no mirar su propio valor.
    vol_close_only = df["volume"].where(is_close_bar)
    vol_close_series = vol_close_only.dropna()
    vol_avg50_close = vol_close_series.shift(1).rolling(window=50, min_periods=10).mean()
    vol_avg50 = vol_avg50_close.reindex(df.index).ffill()

    out = pd.DataFrame(
        {
            "is_close_bar": is_close_bar.astype(float),
            "ret": ret,
            "close_pos": close_pos,
            "vol_avg50": vol_avg50,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, caida_min, vol_mult, hold_bars):
    ind = indicators(df, hora_cierre, caida_min, vol_mult, hold_bars)

    is_close_bar = ind["is_close_bar"] > 0.5
    ret = ind["ret"]
    close_pos = ind["close_pos"]
    vol_avg50 = ind["vol_avg50"]

    debil = ret < -caida_min
    cuartil_inferior = close_pos <= 0.25
    sin_expansion = df["volume"] <= (vol_mult * vol_avg50)

    cond_cierre = (is_close_bar & debil & cuartil_inferior & sin_expansion).fillna(False)

    # La entrada se materializa en la barra POSTERIOR al cierre ya confirmado.
    entries_raw = cond_cierre.shift(1).fillna(False).astype(bool)

    n = len(df)
    highs = df["high"].values
    closes = df["close"].values
    entries_arr = entries_raw.values

    entries_final = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if closes[i] >= entry_high or bars_held >= hold_bars:
                exits[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_high = highs[i]
            bars_held = 0
            entries_final[i] = True

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits