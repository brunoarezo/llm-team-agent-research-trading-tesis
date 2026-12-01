import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_regimen": (80, 320, "int"),
    "ventana_pico": (8, 60, "int"),
    "caida_atr": (1.2, 3.2, "float"),
    "ma_salida": (8, 35, "int"),
    "hold_max": (10, 55, "int"),
}


def _atr(df, periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=periodo, min_periods=periodo).mean()


def indicators(df, ma_regimen, ventana_pico, caida_atr, ma_salida, hold_max):
    close = df["close"]
    high = df["high"]

    media_regimen = close.rolling(window=ma_regimen, min_periods=ma_regimen).mean()
    media_salida = close.rolling(window=ma_salida, min_periods=ma_salida).mean()

    atr = _atr(df, ventana_pico)

    # Pico y ATR calculados sobre ventanas que terminan en la barra PREVIA
    pico_previo = high.rolling(window=ventana_pico, min_periods=ventana_pico).max().shift(1)
    atr_previo = atr.shift(1)

    caida = (pico_previo - close) / atr_previo
    caida = caida.replace([np.inf, -np.inf], np.nan)

    en_regimen = close > media_regimen

    out = pd.DataFrame(index=df.index)
    out["media_regimen"] = media_regimen
    out["media_salida"] = media_salida
    out["pico_previo"] = pico_previo
    out["atr_previo"] = atr_previo
    out["caida_atr"] = caida
    out["en_regimen"] = en_regimen.astype(float)
    return out


def generate_signals(df, ma_regimen, ventana_pico, caida_atr, ma_salida, hold_max):
    ind = indicators(df, ma_regimen, ventana_pico, caida_atr, ma_salida, hold_max)
    close = df["close"]

    en_regimen = ind["en_regimen"] > 0.5
    caida_ok = ind["caida_atr"] >= caida_atr

    entries = (en_regimen & caida_ok).fillna(False)

    recupera = (close >= ind["media_salida"]).fillna(False)
    rompe_regimen = (~en_regimen).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    recupera_arr = recupera.to_numpy()
    rompe_arr = rompe_regimen.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = recupera_arr[i] or rompe_arr[i] or (barras_en_posicion >= hold_max)
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits