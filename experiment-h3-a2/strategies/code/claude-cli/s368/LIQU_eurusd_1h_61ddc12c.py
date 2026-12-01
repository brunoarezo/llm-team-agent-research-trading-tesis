import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (19, 23, "int"),
    "ancho_horas": (2, 6, "int"),
    "mult_rango": (1.0, 3.0, "float"),
    "hold_bars": (3, 15, "int"),
}


def indicators(df, hora_ini, ancho_horas, mult_rango, hold_bars):
    out = pd.DataFrame(index=df.index)

    rng = df["high"] - df["low"]
    out["rango"] = rng
    out["rango_mediana_100"] = rng.rolling(100, min_periods=20).median()

    hour = df.index.hour
    hora_fin = (hora_ini + ancho_horas) % 24
    if hora_ini < hora_fin:
        en_ventana = (hour >= hora_ini) & (hour < hora_fin)
    else:
        en_ventana = (hour >= hora_ini) | (hour < hora_fin)
    out["en_ventana"] = en_ventana

    out["bajista"] = (df["close"] < df["open"]).astype(float)

    bars_per_day = 24
    out["vol_mediana_hora_20d"] = (
        df["volume"]
        .groupby(hour)
        .transform(lambda s: s.rolling(20, min_periods=4).median())
    )

    out["vol_actual"] = df["volume"]

    return out


def generate_signals(df, hora_ini, ancho_horas, mult_rango, hold_bars):
    ind = indicators(df, hora_ini, ancho_horas, mult_rango, hold_bars)

    cond_ventana = ind["en_ventana"].fillna(False)
    cond_bajista = ind["bajista"] == 1.0
    cond_rango = ind["rango"] > (mult_rango * ind["rango_mediana_100"])
    cond_vol_bajo = ind["vol_actual"] < ind["vol_mediana_hora_20d"]

    entries = (
        cond_ventana
        & cond_bajista
        & cond_rango
        & cond_vol_bajo
        & ind["rango_mediana_100"].notna()
        & ind["vol_mediana_hora_20d"].notna()
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_high = np.nan
    bars_in_trade = 0

    entries_arr = entries.values
    high_arr = df["high"].values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if high_arr[i] >= entry_high or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_high = high_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits