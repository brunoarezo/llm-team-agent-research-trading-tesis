import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_entrada": (30, 90, "int"),
    "n_lento": (60, 200, "int"),
    "n_salida": (10, 40, "int"),
    "stop_atr": (1.5, 4.0, "float"),
}


def indicators(df, n_entrada, n_lento, n_salida, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal superior (ruptura de entrada), excluyendo la barra actual
    donchian_high = high.rolling(n_entrada).max().shift(1)

    # Media lenta de tendencia primaria y su valor hace 20 barras
    ma_lenta = close.rolling(n_lento).mean()
    ma_lenta_prev = ma_lenta.shift(20)

    # Canal inferior de salida, excluyendo la barra actual
    donchian_low = low.rolling(n_salida).min().shift(1)

    # ATR(20) clásico
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    # Filtro de actividad: volumen vs mediana de las últimas 50 barras (sin incluir la actual)
    vol_mediana_50 = volume.rolling(50).median().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["ma_lenta"] = ma_lenta
    out["ma_lenta_prev"] = ma_lenta_prev
    out["donchian_low"] = donchian_low
    out["atr20"] = atr20
    out["vol_mediana_50"] = vol_mediana_50
    return out


def generate_signals(df, n_entrada, n_lento, n_salida, stop_atr):
    ind = indicators(df, n_entrada, n_lento, n_salida, stop_atr)
    close = df["close"]
    volume = df["volume"]

    tendencia_alcista = ind["ma_lenta"] > ind["ma_lenta_prev"]
    ruptura = close > ind["donchian_high"]
    actividad_ok = volume >= ind["vol_mediana_50"]

    entries = ruptura & tendencia_alcista & actividad_ok
    entries = entries.fillna(False)

    salida_canal = close < ind["donchian_low"]

    # Stop por ATR: se calcula dinámicamente a partir del precio de entrada
    # (último precio de entrada vigente), sin usar información futura.
    entry_price = pd.Series(np.nan, index=df.index)
    last_entry = np.nan
    in_position = False
    exits = pd.Series(False, index=df.index)

    entries_arr = entries.values
    close_arr = close.values
    salida_canal_arr = salida_canal.fillna(False).values
    atr_arr = ind["atr20"].values

    for i in range(len(df)):
        if in_position:
            stop_nivel = last_entry - stop_atr * atr_arr[i] if not math.isnan(atr_arr[i]) else np.nan
            stop_hit = (not math.isnan(stop_nivel)) and (close_arr[i] < stop_nivel)
            if salida_canal_arr[i] or stop_hit:
                exits.iloc[i] = True
                in_position = False
                last_entry = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            last_entry = close_arr[i]

    return entries, exits