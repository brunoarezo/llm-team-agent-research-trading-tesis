import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "n_vol": (5, 50, "int"),
    "hold_bars": (4, 96, "int"),
}


def indicators(df, n_atr, k_desv, n_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    fecha = pd.Series(df.index.date, index=df.index)
    open_sesion = open_.groupby(fecha).transform("first")

    desplazamiento = close - open_sesion
    mid_price = (high + low) / 2.0

    vol_mediana = volume.rolling(n_vol, min_periods=n_vol).median()

    umbral_entrada = -k_desv * atr
    nivel_salida = open_sesion - (k_desv / 2.0) * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "open_sesion": open_sesion,
            "desplazamiento": desplazamiento,
            "mid_price": mid_price,
            "vol_mediana": vol_mediana,
            "umbral_entrada": umbral_entrada,
            "nivel_salida": nivel_salida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_desv, n_vol, hold_bars):
    ind = indicators(df, n_atr, k_desv, n_vol, hold_bars)

    close = df["close"]
    volume = df["volume"]

    cond_dislocacion = (ind["desplazamiento"] < ind["umbral_entrada"]) & ind[
        "umbral_entrada"
    ].notna()
    cond_agotamiento = close > ind["mid_price"]
    cond_volumen = (volume > ind["vol_mediana"]) & ind["vol_mediana"].notna()

    entry_condition = (cond_dislocacion & cond_agotamiento & cond_volumen).to_numpy()
    exit_price_condition = (close >= ind["nivel_salida"]).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                entry_i = i
        else:
            barras_transcurridas = i - entry_i
            if exit_price_condition[i] or barras_transcurridas >= hold_bars:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits