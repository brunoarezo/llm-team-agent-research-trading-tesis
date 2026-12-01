import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_actividad": (10, 80, "int"),
    "umbral_tics": (0.3, 0.9, "float"),
    "media_len": (10, 120, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, vent_actividad, umbral_tics, media_len, hold_bars):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    vol_mediana = volume.rolling(vent_actividad, min_periods=vent_actividad).median()
    ratio_actividad = volume / vol_mediana

    media_movil = close.rolling(media_len, min_periods=media_len).mean()

    bajista = (close < open_).astype(float)
    bajo_media = (close < media_movil).astype(float)

    max_prev_3 = close.shift(1).rolling(3, min_periods=3).max()

    out = pd.DataFrame(index=df.index)
    out["ratio_actividad"] = ratio_actividad
    out["media_movil"] = media_movil
    out["bajista"] = bajista
    out["bajo_media"] = bajo_media
    out["max_prev_3"] = max_prev_3
    return out


def generate_signals(df, vent_actividad, umbral_tics, media_len, hold_bars):
    ind = indicators(df, vent_actividad, umbral_tics, media_len, hold_bars)

    close = df["close"]

    tics_bajos = ind["ratio_actividad"] < umbral_tics
    cierre_bajista = ind["bajista"] == 1
    bajo_media = ind["bajo_media"] == 1

    entries = tics_bajos & cierre_bajista & bajo_media
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    max_prev_3 = ind["max_prev_3"]

    for i in entry_idx:
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_idx = limite_tiempo
        for j in range(i + 1, limite_tiempo + 1):
            if pd.notna(max_prev_3.iloc[i]) and close.iloc[j] > max_prev_3.iloc[i]:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits