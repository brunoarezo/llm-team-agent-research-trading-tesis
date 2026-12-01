import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),
    "exp_mult": (1.5, 4.0, "float"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, rango_n, exp_mult, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_ma = rango.rolling(rango_n, min_periods=rango_n).mean()

    vol_ma = volume.rolling(rango_n, min_periods=rango_n).mean()

    tercio_inferior = low + (rango / 3.0)
    es_panico = (rango > exp_mult * rango_ma) & (close <= tercio_inferior)

    punto_medio = low + (rango / 2.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(rango_n, min_periods=rango_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_ma"] = rango_ma
    out["vol_ma"] = vol_ma
    out["es_panico"] = es_panico.astype(float)
    out["punto_medio"] = punto_medio
    out["atr"] = atr
    return out


def generate_signals(df, rango_n, exp_mult, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    n = len(df)
    rango = high - low
    rango_ma = rango.rolling(rango_n, min_periods=rango_n).mean()
    vol_ma = volume.rolling(rango_n, min_periods=rango_n).mean()

    tercio_inferior = low + (rango / 3.0)
    es_panico = (rango > exp_mult * rango_ma) & (close <= tercio_inferior)

    punto_medio = low + (rango / 2.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(rango_n, min_periods=rango_n).mean()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_panico_arr = es_panico.to_numpy()
    volume_arr = volume.to_numpy()
    vol_ma_arr = vol_ma.to_numpy()
    close_arr = close.to_numpy()
    punto_medio_arr = punto_medio.to_numpy()
    atr_arr = atr.to_numpy()

    # estado: None = sin panico pendiente ni posicion abierta
    panic_close = None  # cierre de la barra de panico
    panic_mid = None    # punto medio de la barra de panico
    esperando_entrada = False

    en_posicion = False
    entry_idx = None
    entry_price = None

    for i in range(n):
        if not en_posicion:
            # buscar barra de panico (evaluada con datos ya cerrados hasta i)
            if not esperando_entrada:
                if es_panico_arr[i]:
                    esperando_entrada = True
                    panic_close = close_arr[i]
                    panic_mid = punto_medio_arr[i]
            else:
                # comprobar condiciones de entrada en barra i (posterior a panico)
                if not np.isnan(vol_ma_arr[i]) and volume_arr[i] < vol_ma_arr[i] and close_arr[i] > panic_close:
                    entries.iloc[i] = True
                    en_posicion = True
                    entry_idx = i
                    entry_price = close_arr[i]
                    esperando_entrada = False
                    panic_close = None
                    panic_mid_active = panic_mid
                    panic_mid = None
                elif es_panico_arr[i]:
                    # nueva barra de panico mas reciente sustituye la anterior
                    panic_close = close_arr[i]
                    panic_mid = punto_medio_arr[i]
        else:
            barras_en_pos = i - entry_idx
            stop_price = entry_price - stop_atr * atr_arr[entry_idx] if not np.isnan(atr_arr[entry_idx]) else -np.inf

            salir = False
            if close_arr[i] > panic_mid_active:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif close_arr[i] < stop_price:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                entry_idx = None
                entry_price = None
                panic_mid_active = None

    return entries, exits