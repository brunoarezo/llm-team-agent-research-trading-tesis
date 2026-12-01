import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.2, 2.0, "float"),
    "ventana_atr": (5, 30, "int"),
    "hold_bars": (1, 4, "int"),
    "hora_cierre": (14, 15, "int"),
}


def _atr_relativo(df, ventana_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()
    atr_rel = atr / close
    return atr_rel


def indicators(df, umbral_debilidad, ventana_atr, hold_bars, hora_cierre):
    close = df["close"]
    open_ = df["open"]

    atr_rel = _atr_relativo(df, ventana_atr)
    ret_barra = close / open_ - 1.0

    # La barra regular de cierre es la que EMPIEZA a la hora "hora_cierre"
    # (ej. 15:00 ET para barras de 1h en una sesion que cierra a las 16:00 ET).
    # Esto se conoce de antemano por la estructura horaria del mercado, no
    # requiere mirar hacia adelante en los datos.
    es_barra_cierre = df.index.hour == hora_cierre
    es_barra_cierre = pd.Series(es_barra_cierre, index=df.index)

    umbral_retorno = -umbral_debilidad * atr_rel

    out = pd.DataFrame(
        {
            "atr_relativo": atr_rel,
            "retorno_barra": ret_barra,
            "umbral_retorno": umbral_retorno,
            "es_barra_cierre": es_barra_cierre.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_debilidad, ventana_atr, hold_bars, hora_cierre):
    ind = indicators(df, umbral_debilidad, ventana_atr, hold_bars, hora_cierre)

    es_barra_cierre = ind["es_barra_cierre"] > 0.5
    debilidad = ind["retorno_barra"] < ind["umbral_retorno"]

    entries_raw = (es_barra_cierre & debilidad).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries_raw.to_numpy())

    for i in entry_idx:
        exit_i = i + hold_bars
        if exit_i >= n:
            # No hay suficientes barras futuras conocidas todavia (datos
            # aun no disponibles en ese momento); no se puede fijar la
            # salida, asi que tampoco se abre esta entrada.
            continue
        entries.iloc[i] = True
        exits.iloc[exit_i] = True

    return entries, exits