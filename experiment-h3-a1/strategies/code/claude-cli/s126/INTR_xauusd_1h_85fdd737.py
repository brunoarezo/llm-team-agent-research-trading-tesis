import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (18, 23, "int"),
    "ancho_horas": (2, 6, "int"),
    "ventana_mediana": (50, 300, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, hora_ini, ancho_horas, ventana_mediana, hold_bars):
    close = df["close"]
    volume = df["volume"]
    hour = df.index.hour

    ret = close.pct_change()

    hora_ini = int(hora_ini)
    ancho_horas = int(ancho_horas)
    horas_franja = [(hora_ini + i) % 24 for i in range(ancho_horas)]
    en_franja = pd.Series(np.isin(hour, horas_franja), index=df.index)

    vol_mediana_hora = pd.Series(index=df.index, dtype=float)
    for h in range(24):
        mask = hour == h
        if mask.any():
            serie_hora = volume.where(mask)
            mediana_h = serie_hora.rolling(window=int(ventana_mediana), min_periods=5).median()
            mediana_h = mediana_h.ffill()
            vol_mediana_hora.loc[mask] = mediana_h.loc[mask]

    libro_fino = volume < vol_mediana_hora

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["en_franja"] = en_franja.astype(float)
    out["vol_mediana_hora"] = vol_mediana_hora
    out["libro_fino"] = libro_fino.astype(float)
    out["signal_high"] = df["high"]
    return out


def generate_signals(df, hora_ini, ancho_horas, ventana_mediana, hold_bars):
    ind = indicators(df, hora_ini, ancho_horas, ventana_mediana, hold_bars)

    ret_neg = ind["ret"] < 0
    en_franja = ind["en_franja"] == 1.0
    libro_fino = ind["libro_fino"] == 1.0

    entries = (en_franja & ret_neg & libro_fino).fillna(False)

    hold_bars = int(hold_bars)
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    high = df["high"].values
    signal_high = ind["signal_high"].values

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if high[j] > signal_high[i]:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits