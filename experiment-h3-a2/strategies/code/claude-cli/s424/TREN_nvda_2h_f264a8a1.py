import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_bars": (10, 60, "int"),
    "persist_frac": (0.5, 0.9, "float"),
    "atr_mult": (1.0, 5.0, "float"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, canal_bars, persist_frac, atr_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    roll_max = high.rolling(canal_bars, min_periods=canal_bars).max()
    roll_min = low.rolling(canal_bars, min_periods=canal_bars).min()
    rango = (roll_max - roll_min).replace(0, np.nan)

    pos_canal = (close - roll_min) / rango

    punto_medio = (roll_max + roll_min) / 2.0
    por_encima_medio = (close > punto_medio).astype(float)

    mitad = max(int(canal_bars / 2), 1)
    persist_ratio = por_encima_medio.rolling(mitad, min_periods=mitad).mean()

    vol_mediana = volume.rolling(canal_bars, min_periods=canal_bars).median()
    vol_media_3 = volume.rolling(3, min_periods=3).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "pos_canal": pos_canal,
            "persist_ratio": persist_ratio,
            "vol_media_3": vol_media_3,
            "vol_mediana": vol_mediana,
            "atr14": atr14,
            "roll_max": roll_max,
            "roll_min": roll_min,
        },
        index=df.index,
    )
    return out


def generate_signals(df, canal_bars, persist_frac, atr_mult, max_hold):
    ind = indicators(df, canal_bars, persist_frac, atr_mult, max_hold)
    close = df["close"]

    entry_cond = (
        (ind["pos_canal"] > 0.70)
        & (ind["persist_ratio"] >= persist_frac)
        & (ind["vol_media_3"] > ind["vol_mediana"])
    )
    entry_cond = entry_cond.fillna(False)

    exit_cond_canal = (ind["pos_canal"] < 0.40).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    max_close_desde_entrada = -np.inf

    close_vals = close.values
    atr_vals = ind["atr14"].values
    entry_vals = entry_cond.values
    exit_canal_vals = exit_cond_canal.values

    for i in range(n):
        if not en_posicion:
            if entry_vals[i]:
                entries.iat[i] = True
                en_posicion = True
                barras_en_pos = 0
                max_close_desde_entrada = close_vals[i]
        else:
            barras_en_pos += 1
            if close_vals[i] > max_close_desde_entrada:
                max_close_desde_entrada = close_vals[i]

            atr_actual = atr_vals[i]
            retroceso_excesivo = False
            if not np.isnan(atr_actual):
                retroceso_excesivo = (
                    max_close_desde_entrada - close_vals[i]
                ) > (atr_mult * atr_actual)

            salir = (
                exit_canal_vals[i]
                or retroceso_excesivo
                or (barras_en_pos >= max_hold)
            )

            if salir:
                exits.iat[i] = True
                en_posicion = False
                barras_en_pos = 0
                max_close_desde_entrada = -np.inf

    return entries, exits