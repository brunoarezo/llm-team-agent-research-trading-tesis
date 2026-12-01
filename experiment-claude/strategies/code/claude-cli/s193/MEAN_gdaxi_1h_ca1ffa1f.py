import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "hora_ini": (13, 16, "int"),
    "hora_fin": (15, 18, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, n_vol, k_sigma, hora_ini, hora_fin, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ret = close.pct_change()
    sigma = ret.rolling(window=n_vol, min_periods=n_vol).std().shift(1)

    hour = pd.Series(df.index.hour, index=df.index)
    if hora_fin >= hora_ini:
        en_ventana = (hour >= hora_ini) & (hour <= hora_fin)
    else:
        en_ventana = (hour >= hora_ini) | (hour <= hora_fin)

    umbral_caida = -k_sigma * sigma
    vela_bajista = close < open_

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["umbral_caida"] = umbral_caida
    out["en_ventana"] = en_ventana
    out["vela_bajista"] = vela_bajista
    return out


def generate_signals(df, n_vol, k_sigma, hora_ini, hora_fin, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n_vol, k_sigma, hora_ini, hora_fin, hold_bars)

    condicion_senal = (
        ind["en_ventana"]
        & (ind["ret"] < ind["umbral_caida"])
        & ind["vela_bajista"]
        & ind["sigma"].notna()
    )

    # La señal se detecta en la barra t (cierre), la entrada real se ejecuta
    # en la apertura de t+1: desplazamos la señal una barra hacia delante.
    entries = condicion_senal.shift(1).fillna(False).astype(bool)

    # close[t-1] previo a la barra de señal: nivel de recuperación completa.
    close_prev_senal = close.shift(1)
    # Alineado con la barra de entrada (t+1): el nivel de referencia es el
    # close anterior a la barra de señal t, es decir close[t-1] visto desde t+1
    # equivale a close.shift(2) en el índice de la barra de entrada.
    nivel_recuperacion = close_prev_senal.shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    idx_entradas = np.where(entries.values)[0]

    for i in idx_entradas:
        salida_temporal = i + hold_bars
        objetivo = nivel_recuperacion.iloc[i]

        limite = min(salida_temporal, n - 1)
        salida_anticipada = None
        for j in range(i + 1, limite + 1):
            if pd.notna(objetivo) and close.iloc[j] >= objetivo:
                salida_anticipada = j
                break

        if salida_anticipada is not None:
            exits.iloc[salida_anticipada] = True
        elif salida_temporal < n:
            exits.iloc[salida_temporal] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits