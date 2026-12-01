import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_n": (20, 80, "int"),
    "pct_umbral": (0.55, 0.95, "float"),
    "vol_mult": (1.1, 3.0, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, vent_n, pct_umbral, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rango_rel = (high - low) / close

    rango_rel_pct = rango_rel.rolling(vent_n, min_periods=vent_n).apply(
        lambda x: (x < x.iloc[-1]).mean(), raw=False
    )

    vol_media = volume.rolling(vent_n, min_periods=vent_n).mean()
    vol_ratio = volume / vol_media

    bar_bajista = close < close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["rango_rel_pct"] = rango_rel_pct
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["bar_bajista"] = bar_bajista
    return out


def generate_signals(df, vent_n, pct_umbral, vol_mult, hold_max):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, vent_n, pct_umbral, vol_mult, hold_max)

    prev_bajista = ind["bar_bajista"].shift(1)
    prev_rango_pct = ind["rango_rel_pct"].shift(1)
    prev_vol_ratio = ind["vol_ratio"].shift(1)
    prev_low = low.shift(1)

    entradas = (
        prev_bajista.fillna(False)
        & (prev_rango_pct > pct_umbral)
        & (prev_vol_ratio > vol_mult)
    ).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    vol_media = ind["vol_media"].values
    volume_vals = volume.values
    close_vals = close.values
    low_vals = low.values
    entradas_vals = entradas.values

    en_posicion = False
    barras_en_pos = 0
    precio_entrada = None
    min_barra_senal = None

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            vol_normalizado = (
                not np.isnan(vol_media[i]) and volume_vals[i] < vol_media[i]
            )
            precio_superado = close_vals[i] > precio_entrada
            cae_bajo_minimo = low_vals[i] < min_barra_senal

            if (vol_normalizado and precio_superado) or (
                barras_en_pos >= hold_max
            ) or cae_bajo_minimo:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
                precio_entrada = None
                min_barra_senal = None

        if (not en_posicion) and entradas_vals[i]:
            en_posicion = True
            barras_en_pos = 0
            precio_entrada = close_vals[i]
            min_barra_senal = low_vals[i - 1] if i > 0 else low_vals[i]

    return entradas, salidas