import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (10, 60, "int"),
    "pctl_bajo": (10.0, 40.0, "float"),
    "k_caida": (0.3, 2.0, "float"),
    "hold_max": (3, 20, "int"),
}


def _hora_key(index):
    # Clave de agrupación por hora:minuto del día, para comparar cada barra
    # solo contra barras de la misma franja horaria en días anteriores.
    return index.hour * 100 + index.minute


def indicators(df, n_lookback, pctl_bajo, k_caida, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rng = (high - low)
    rango_medio = rng.rolling(n_lookback, min_periods=n_lookback).mean()

    hkey = pd.Series(_hora_key(df.index), index=df.index)

    vol_pctl_bajo = pd.Series(index=df.index, dtype=float)
    vol_mediana = pd.Series(index=df.index, dtype=float)

    # Para cada franja horaria (misma hora:minuto del día), calculamos
    # percentiles sobre una ventana de las N barras previas de esa misma
    # franja (shift(1) para no incluir la barra actual), evitando look-ahead.
    for key, idx in hkey.groupby(hkey).groups.items():
        sub_vol = volume.loc[idx].sort_index()
        roll_low = sub_vol.rolling(n_lookback, min_periods=n_lookback).quantile(
            pctl_bajo / 100.0
        )
        roll_med = sub_vol.rolling(n_lookback, min_periods=n_lookback).median()
        vol_pctl_bajo.loc[sub_vol.index] = roll_low.shift(1)
        vol_mediana.loc[sub_vol.index] = roll_med.shift(1)

    caida = open_ - close
    umbral_caida = k_caida * rango_medio

    out = pd.DataFrame(index=df.index)
    out["volume"] = volume
    out["vol_pctl_bajo"] = vol_pctl_bajo
    out["vol_mediana"] = vol_mediana
    out["rango_medio"] = rango_medio
    out["caida"] = caida
    out["umbral_caida"] = umbral_caida
    return out


def generate_signals(df, n_lookback, pctl_bajo, k_caida, hold_max):
    ind = indicators(df, n_lookback, pctl_bajo, k_caida, hold_max)

    cond_vol_bajo = ind["volume"] < ind["vol_pctl_bajo"]
    cond_caida = ind["caida"] > ind["umbral_caida"]

    entries_raw = (cond_vol_bajo & cond_caida).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    volume = ind["volume"].values
    vol_mediana = ind["vol_mediana"].values
    entries_raw_vals = entries_raw.values

    in_position = False
    bars_in_pos = 0
    entry_i = -1

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_i = i
        else:
            bars_in_pos += 1
            reactivacion = (
                not np.isnan(vol_mediana[i]) and volume[i] > vol_mediana[i]
            )
            tiempo_agotado = bars_in_pos >= hold_max
            if reactivacion or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_i = -1

    return entries, exits