import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 40, "int"),                # ventana para el rango típico (ATR simple sobre el rango de la barra)
    "k_rango": (1.2, 3.5, "float"),         # múltiplo del rango típico que define una barra "extrema"
    "umbral_recuperacion": (0.55, 0.85, "float"),  # posición mínima del cierre dentro del rango de la barra
    "hold_bars": (2, 20, "int"),            # barras máximas en posición antes de salir por tiempo
}


def indicators(df, atr_n, k_rango, umbral_recuperacion, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    rango_barra = high - low
    # rango típico: media móvil del rango usando solo la barra actual y las atr_n-1 anteriores (sin fuga de futuro)
    atr = rango_barra.rolling(atr_n, min_periods=atr_n).mean()

    ratio_rango = rango_barra / atr.replace(0, np.nan)

    # posición del cierre dentro del rango de la barra: 0 = en el low, 1 = en el high
    posicion_cierre = np.where(
        rango_barra > 0, (close - low) / rango_barra.replace(0, np.nan), np.nan
    )
    posicion_cierre = pd.Series(posicion_cierre, index=df.index)

    # marca si la barra fue "empujada hacia abajo": el low perforó el cierre previo
    empuje_bajista = (low < prev_close).astype(float)

    out = pd.DataFrame(
        {
            "rango_barra": rango_barra,
            "atr": atr,
            "ratio_rango": ratio_rango,
            "posicion_cierre": posicion_cierre,
            "prev_close": prev_close,
            "empuje_bajista": empuje_bajista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_rango, umbral_recuperacion, hold_bars):
    ind = indicators(df, atr_n, k_rango, umbral_recuperacion, hold_bars)

    cond_A = ind["ratio_rango"] > k_rango
    cond_B = (ind["posicion_cierre"] > umbral_recuperacion) & (ind["empuje_bajista"] > 0)

    senal_bruta = (cond_A & cond_B).fillna(False).to_numpy()

    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    signal_high = np.nan
    signal_low = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = False
            if barras_en_posicion >= hold_bars:
                salir = True
            elif close_arr[i] > signal_high:
                salir = True
            elif close_arr[i] < signal_low:
                salir = True

            if salir:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                signal_high = np.nan
                signal_low = np.nan
        else:
            if senal_bruta[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
                signal_high = high_arr[i]
                signal_low = low_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s