import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_ventana": (60, 220, "int"),
    "z_caida": (1.5, 3.2, "float"),
    "cola_min": (0.3, 0.7, "float"),
    "ma_regimen": (80, 220, "int"),
    "hold_max": (4, 28, "int"),
}


def indicators(df, z_ventana, z_caida, cola_min, ma_regimen, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    media_ret = log_ret.rolling(z_ventana, min_periods=z_ventana).mean()
    std_ret = log_ret.rolling(z_ventana, min_periods=z_ventana).std()
    z_score = (log_ret - media_ret) / std_ret.replace(0, np.nan)

    rango = (high - low).replace(0, np.nan)
    cola_inferior = (close - low) / rango

    ma_reg = close.rolling(ma_regimen, min_periods=ma_regimen).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "z_score": z_score,
            "cola_inferior": cola_inferior,
            "ma_regimen": ma_reg,
            "atr14": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, z_ventana, z_caida, cola_min, ma_regimen, hold_max):
    ind = indicators(df, z_ventana, z_caida, cola_min, ma_regimen, hold_max)
    close = df["close"]
    low = df["low"]

    cond_caida = ind["z_score"] < -z_caida
    cond_cola = ind["cola_inferior"] > cola_min
    cond_regimen = close > ind["ma_regimen"]

    entradas_raw = (cond_caida & cond_cola & cond_regimen).fillna(False)

    ma_corto = close.rolling(20, min_periods=20).mean()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = ind["atr14"].to_numpy()
    ma_corto_arr = ma_corto.to_numpy()
    entradas_raw_arr = entradas_raw.to_numpy()

    en_posicion = False
    barra_entrada = -1
    low_entrada = np.nan
    stop_nivel = np.nan

    for i in range(n):
        if en_posicion:
            salir = False

            if close_arr[i] > ma_corto_arr[i]:
                salir = True

            if (i - barra_entrada) >= hold_max:
                salir = True

            if not np.isnan(stop_nivel) and close_arr[i] < stop_nivel:
                salir = True

            if salir:
                exits[i] = True
                en_posicion = False
                barra_entrada = -1
                low_entrada = np.nan
                stop_nivel = np.nan
            continue

        if entradas_raw_arr[i]:
            entries[i] = True
            en_posicion = True
            barra_entrada = i
            low_entrada = low_arr[i]
            margen = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0
            stop_nivel = low_entrada - margen

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits