import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (20, 23, "int"),
    "ancho_horas": (2, 6, "int"),
    "ventana_vol": (10, 60, "int"),
    "quantile_q": (0.3, 0.8, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, hora_ini, ancho_horas, ventana_vol, quantile_q, hold_bars):
    out = pd.DataFrame(index=df.index)

    hora = df.index.hour
    hora_fin = (hora_ini + ancho_horas) % 24

    if hora_ini <= hora_fin:
        en_franja = (hora >= hora_ini) & (hora <= hora_fin)
    else:
        en_franja = (hora >= hora_ini) | (hora <= hora_fin)

    out["en_franja"] = en_franja

    mediana_vol = df["volume"].rolling(ventana_vol, min_periods=ventana_vol).median()
    out["mediana_vol_rodante"] = mediana_vol
    out["umbral_vol"] = mediana_vol * quantile_q

    media_close = df["close"].rolling(ventana_vol, min_periods=ventana_vol).mean()
    out["media_close_rodante"] = media_close

    out["volume_prev"] = df["volume"].shift(1)
    out["umbral_vol_prev"] = out["umbral_vol"].shift(1)
    out["close_prev"] = df["close"].shift(1)
    out["media_close_prev"] = media_close.shift(1)

    out["cond_volumen_bajo"] = out["volume_prev"] < out["umbral_vol_prev"]
    out["cond_close_bajo_media"] = out["close_prev"] < out["media_close_prev"]

    return out


def generate_signals(df, hora_ini, ancho_horas, ventana_vol, quantile_q, hold_bars):
    ind = indicators(df, hora_ini, ancho_horas, ventana_vol, quantile_q, hold_bars)

    entries = (
        ind["en_franja"]
        & ind["cond_volumen_bajo"]
        & ind["cond_close_bajo_media"]
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close = df["close"].to_numpy()
    media_close_rodante = ind["media_close_rodante"].to_numpy()

    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        for j in range(i + 1, exit_i + 1):
            if not np.isnan(media_close_rodante[j]) and close[j] > media_close_rodante[j]:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits