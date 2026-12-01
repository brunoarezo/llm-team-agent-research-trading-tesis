import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "pct_rango": (0.03, 0.30, "float"),
    "confirm_bars": (2, 8, "int"),
    "hold_bars": (3, 30, "int"),
    "k_stop": (1.5, 6.0, "float"),
}


def indicators(df, lookback, pct_rango, confirm_bars, hold_bars, k_stop):
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    # Rango de cada barra (proxy de volatilidad intrabarra)
    rango = (high - low)

    # Percentil (0-1) del rango y del volumen de tics de la barra actual
    # dentro de la ventana de las ultimas `lookback` barras (incluye la propia
    # barra, que ya esta cerrada -> no hay uso de datos futuros).
    rango_pct_rank = rango.rolling(lookback, min_periods=lookback).rank(pct=True)
    vol_pct_rank = volume.rolling(lookback, min_periods=lookback).rank(pct=True)

    # Compresion sostenida: media del rango de las ultimas `confirm_bars`
    # barras comparada contra la mediana de la ventana completa.
    rango_confirm_mean = rango.rolling(confirm_bars, min_periods=confirm_bars).mean()
    rango_mediana_ventana = rango.rolling(lookback, min_periods=lookback).median()

    # Linea base para el stop de expansion: media del rango de la ventana
    # anterior (desplazada un lugar hacia atras para no incluir la propia
    # barra de ruptura y evitar que la media se autoinfle).
    rango_media_ventana = rango.rolling(lookback, min_periods=lookback).mean()
    rango_media_previa = rango_media_ventana.shift(1)
    umbral_stop = k_stop * rango_media_previa

    out = pd.DataFrame(
        {
            "rango": rango,
            "volumen_tics": volume,
            "rango_pct_rank": rango_pct_rank,
            "vol_pct_rank": vol_pct_rank,
            "rango_confirm_mean": rango_confirm_mean,
            "rango_mediana_ventana": rango_mediana_ventana,
            "rango_media_previa": rango_media_previa,
            "umbral_stop": umbral_stop,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, pct_rango, confirm_bars, hold_bars, k_stop):
    ind = indicators(
        df,
        lookback=lookback,
        pct_rango=pct_rango,
        confirm_bars=confirm_bars,
        hold_bars=hold_bars,
        k_stop=k_stop,
    )

    cond_rango = ind["rango_pct_rank"] <= pct_rango
    cond_volumen = ind["vol_pct_rank"] <= pct_rango
    cond_sostenida = ind["rango_confirm_mean"] < ind["rango_mediana_ventana"]

    entries = (cond_rango & cond_volumen & cond_sostenida).fillna(False)
    entries = entries.astype(bool)

    # Salida por tiempo: exactamente `hold_bars` barras despues de cada
    # entrada (shift positivo => solo mira hacia atras, sin fuga de futuro).
    salida_tiempo = entries.shift(hold_bars, fill_value=False)

    # Salida por ruptura de la compresion: el rango de la barra actual
    # supera k_stop veces la media de rango previa.
    salida_stop = (ind["rango"] > ind["umbral_stop"]).fillna(False)

    exits = (salida_tiempo | salida_stop).astype(bool)

    return entries, exits