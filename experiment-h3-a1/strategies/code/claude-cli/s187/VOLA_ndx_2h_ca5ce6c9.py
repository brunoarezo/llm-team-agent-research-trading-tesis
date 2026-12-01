import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (4, 12, "int"),
    "pct_bajo": (15.0, 40.0, "float"),
    "factor_tics": (0.70, 1.10, "float"),
    "n_regimen": (60, 150, "int"),
    "hold_bars": (5, 20, "int"),
}


def indicators(df, n_rango, pct_bajo, factor_tics, n_regimen, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango_rel = (high - low) / close
    media_rango = rango_rel.rolling(n_rango).mean()

    ventana_pct = 250
    min_periodos = max(30, ventana_pct // 5)
    umbral_pct_bajo = media_rango.rolling(ventana_pct, min_periods=min_periodos).quantile(
        pct_bajo / 100.0
    )

    media_volumen = volume.rolling(n_rango).mean()
    umbral_volumen = media_volumen * factor_tics

    sma_regimen = close.rolling(n_regimen).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["media_rango"] = media_rango
    out["umbral_pct_bajo"] = umbral_pct_bajo
    out["volumen"] = volume
    out["umbral_volumen"] = umbral_volumen
    out["sma_regimen"] = sma_regimen
    out["compresion"] = media_rango < umbral_pct_bajo
    out["actividad_ok"] = volume >= umbral_volumen
    out["regimen_alcista"] = close > sma_regimen
    return out


def generate_signals(df, n_rango, pct_bajo, factor_tics, n_regimen, hold_bars):
    ind = indicators(df, n_rango, pct_bajo, factor_tics, n_regimen, hold_bars)

    condicion_entrada = (
        ind["compresion"] & ind["actividad_ok"] & ind["regimen_alcista"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    media_rango_entrada = np.nan

    rango_rel = ind["rango_rel"].values
    media_rango = ind["media_rango"].values
    cond_entrada = condicion_entrada.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            expansion = False
            if not np.isnan(media_rango_entrada) and not np.isnan(rango_rel[i]):
                expansion = rango_rel[i] > 2.0 * media_rango_entrada
            if barras_en_posicion >= hold_bars or expansion:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                media_rango_entrada = np.nan
            continue

        if cond_entrada[i]:
            entries_arr[i] = True
            en_posicion = True
            barras_en_posicion = 0
            media_rango_entrada = media_rango[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits