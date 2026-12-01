import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_solape": (12, 16, "int"),
    "barras_rango": (5, 30, "int"),
    "mult_contraccion": (0.5, 1.5, "float"),
    "hold_bars": (2, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(periodo, min_periods=periodo).mean()
    return atr


def indicators(df, hora_solape, barras_rango, mult_contraccion, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_barra = high - low
    rango_medio = rango_barra.rolling(barras_rango, min_periods=barras_rango).mean().shift(1)

    atr14 = _atr(df, 14)

    media_cierres = close.rolling(barras_rango, min_periods=barras_rango).mean().shift(1)

    hora = df.index.hour
    es_hora_solape = pd.Series(hora == hora_solape, index=df.index)

    close_prev = close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango_medio"] = rango_medio
    out["atr14"] = atr14
    out["umbral_contraccion"] = mult_contraccion * atr14
    out["media_cierres"] = media_cierres
    out["close_prev"] = close_prev
    out["es_hora_solape"] = es_hora_solape.astype(float)
    out["mercado_contraido"] = (rango_medio < out["umbral_contraccion"]).astype(float)
    out["precio_bajo_media"] = (close_prev < media_cierres).astype(float)
    out["rango_actual"] = rango_barra
    return out


def generate_signals(df, hora_solape, barras_rango, mult_contraccion, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_barra = high - low
    rango_medio = rango_barra.rolling(barras_rango, min_periods=barras_rango).mean().shift(1)
    atr14 = _atr(df, 14)
    media_cierres = close.rolling(barras_rango, min_periods=barras_rango).mean().shift(1)
    close_prev = close.shift(1)

    hora = df.index.hour
    es_hora_solape = pd.Series(hora == hora_solape, index=df.index)

    mercado_contraido = rango_medio < (mult_contraccion * atr14)
    precio_bajo_media = close_prev < media_cierres

    entries_raw = es_hora_solape & mercado_contraido & precio_bajo_media
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    precio_entrada = np.nan

    entries_arr = entries_raw.values
    rango_arr = rango_barra.values
    atr_arr = atr14.values
    close_arr = close.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_arr[i]:
                entries_out[i] = True
                en_posicion = True
                barras_en_pos = 0
                precio_entrada = close_arr[i]
        else:
            barras_en_pos += 1
            salir = False

            if barras_en_pos >= hold_bars:
                salir = True

            if not np.isnan(rango_arr[i]) and not np.isnan(atr_arr[i]):
                if rango_arr[i] > 2.0 * atr_arr[i]:
                    salir = True

            if not np.isnan(atr_arr[i]):
                if close_arr[i] <= precio_entrada - stop_atr * atr_arr[i]:
                    salir = True

            if salir:
                exits_out[i] = True
                en_posicion = False
                barras_en_pos = 0
                precio_entrada = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits