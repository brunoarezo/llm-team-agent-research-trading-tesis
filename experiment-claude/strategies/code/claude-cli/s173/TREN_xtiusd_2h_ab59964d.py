import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (20, 80, "int"),
    "n_tics": (5, 30, "int"),
    "k_atr": (1.5, 6.0, "float"),
}


def indicators(df, ma_rapida, ma_lenta, n_tics, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma_rapida_val = close.rolling(ma_rapida).mean()
    ma_lenta_val = close.rolling(ma_lenta).mean()

    vol_medio = volume.rolling(n_tics).mean()
    vol_mediana_200 = vol_medio.rolling(200).median()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_rapida"] = ma_rapida_val
    out["ma_lenta"] = ma_lenta_val
    out["vol_medio"] = vol_medio
    out["vol_mediana_200"] = vol_mediana_200
    out["atr14"] = atr14
    return out


def generate_signals(df, ma_rapida, ma_lenta, n_tics, k_atr):
    ind = indicators(df, ma_rapida, ma_lenta, n_tics, k_atr)

    ma_r = ind["ma_rapida"]
    ma_l = ind["ma_lenta"]
    vol_medio = ind["vol_medio"]
    vol_mediana_200 = ind["vol_mediana_200"]
    atr14 = ind["atr14"]

    ma_r_prev = ma_r.shift(1)
    ma_l_prev = ma_l.shift(1)

    cruce_alcista = (ma_r_prev <= ma_l_prev) & (ma_r > ma_l)
    cruce_bajista = (ma_r_prev >= ma_l_prev) & (ma_r < ma_l)

    filtro_actividad = vol_medio > vol_mediana_200

    entries = (cruce_alcista & filtro_actividad).fillna(False)

    close = df["close"]
    n = len(df)
    en_posicion = False
    max_desde_entrada = np.nan
    exits_arr = np.zeros(n, dtype=bool)

    close_vals = close.values
    entries_vals = entries.values
    cruce_bajista_vals = cruce_bajista.fillna(False).values
    atr_vals = atr14.values

    for i in range(n):
        if en_posicion:
            if close_vals[i] > max_desde_entrada or np.isnan(max_desde_entrada):
                max_desde_entrada = close_vals[i] if np.isnan(max_desde_entrada) else max(max_desde_entrada, close_vals[i])

            atr_i = atr_vals[i]
            trailing_hit = False
            if not np.isnan(atr_i) and not np.isnan(max_desde_entrada):
                trailing_hit = close_vals[i] < (max_desde_entrada - k_atr * atr_i)

            salida = cruce_bajista_vals[i] or trailing_hit

            if salida:
                exits_arr[i] = True
                en_posicion = False
                max_desde_entrada = np.nan
            elif entries_vals[i]:
                # ya en posición, entrada redundante se ignora para el estado
                pass
        else:
            if entries_vals[i]:
                en_posicion = True
                max_desde_entrada = close_vals[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits