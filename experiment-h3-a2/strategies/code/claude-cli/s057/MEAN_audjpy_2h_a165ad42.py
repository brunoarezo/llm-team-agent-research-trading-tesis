import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "ventana": (2, 12, "int"),
    "k_caida": (1.0, 3.5, "float"),
    "k_stop": (0.5, 3.0, "float"),
    "max_barras": (5, 40, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, atr_period, ventana, k_caida, k_stop, max_barras):
    atr = _atr(df, atr_period)

    caida = df["close"].shift(ventana) - df["close"]
    caida_en_atr = caida / atr

    rango_barra = (df["high"] - df["low"]).replace(0, np.nan)
    posicion_en_rango = (df["close"] - df["low"]) / rango_barra

    vol_media = df["volume"].rolling(atr_period, min_periods=atr_period).mean()
    vol_ratio = df["volume"] / vol_media

    ma_precio = df["close"].rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame({
        "atr": atr,
        "caida_en_atr": caida_en_atr,
        "posicion_en_rango": posicion_en_rango,
        "vol_ratio": vol_ratio,
        "ma_precio": ma_precio,
        "umbral_caida": k_caida,
        "umbral_stop": k_stop * atr,
    }, index=df.index)
    return out


def generate_signals(df, atr_period, ventana, k_caida, k_stop, max_barras):
    ind = indicators(df, atr_period, ventana, k_caida, k_stop, max_barras)

    caida_suficiente = ind["caida_en_atr"] >= k_caida
    cierre_tercio_superior = ind["posicion_en_rango"] >= (2.0 / 3.0)
    volumen_confirmado = ind["vol_ratio"] > 1.0

    entries = caida_suficiente & cierre_tercio_superior & volumen_confirmado
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    ma = ind["ma_precio"].values
    stop_dist = ind["umbral_stop"].values
    entries_arr = entries.values

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recupera_media = (not np.isnan(ma[i])) and close[i] >= ma[i]
            tope_tiempo = bars_in_trade >= max_barras
            stop_hit = (not np.isnan(stop_dist[i])) and close[i] <= (entry_price - stop_dist[i])

            if recupera_media or tope_tiempo or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close[i]
            bars_in_trade = 0

    entries = entries & (~exits)

    return entries, exits