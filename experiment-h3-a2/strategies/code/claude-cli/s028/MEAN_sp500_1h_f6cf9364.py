import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (100, 1000, "int"),
    "k_std": (0.5, 3.0, "float"),
    "v_mult": (1.0, 3.0, "float"),
    "ma_largo": (20, 200, "int"),
    "h_barras": (1, 8, "int"),
}


def indicators(df, vol_lookback, k_std, v_mult, ma_largo, h_barras):
    close = df["close"]
    volume = df["volume"]

    ret_1h = close.pct_change()

    # Desviacion tipica del retorno horario, medida solo con datos pasados
    # (min_periods evita usar una ventana llena de NaN al inicio, pero no
    # mira hacia adelante).
    roll_std = ret_1h.rolling(vol_lookback, min_periods=max(20, vol_lookback // 5)).std()

    # Volumen medio de las ultimas N barras (excluye la barra actual para no
    # inflar el propio umbral con el pico que estamos detectando).
    vol_media = volume.shift(1).rolling(vol_lookback, min_periods=max(20, vol_lookback // 5)).mean()
    vol_ratio = volume / vol_media

    umbral_ret = -k_std * roll_std

    ma_larga = close.rolling(ma_largo, min_periods=ma_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_1h"] = ret_1h
    out["roll_std"] = roll_std
    out["umbral_ret"] = umbral_ret
    out["vol_ratio"] = vol_ratio
    out["ma_larga"] = ma_larga
    out["close_vs_ma"] = close - ma_larga
    return out


def generate_signals(df, vol_lookback, k_std, v_mult, ma_largo, h_barras):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, vol_lookback, k_std, v_mult, ma_largo, h_barras)

    caida_fuerte = ind["ret_1h"] < ind["umbral_ret"]
    tics_altos = ind["vol_ratio"] > v_mult
    contexto_alcista = close > ind["ma_larga"]

    entries = caida_fuerte & tics_altos & contexto_alcista
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        high_entrada = high.iloc[i]

        limite = min(i + h_barras, n - 1)

        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if high.iloc[j] >= high_entrada:
                exits.iloc[j] = True
                salida_hecha = True
                break

        if not salida_hecha:
            exits.iloc[limite] = True

    return entries, exits