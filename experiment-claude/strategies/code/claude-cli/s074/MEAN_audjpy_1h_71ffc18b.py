import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_ma": (10, 60, "int"),
    "umbral_sd": (1.0, 4.0, "float"),
    "n_barras": (2, 10, "int"),
    "exp_rango": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ventana_ma, umbral_sd, n_barras, exp_rango, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ventana_ma).mean()
    ret = close.pct_change()
    sd_ret = ret.rolling(ventana_ma).std()

    # banda inferior expresada como precio: ma menos umbral_sd desviaciones típicas
    # de retorno, escaladas al nivel de precio mediante la propia media móvil
    banda_inferior = ma * (1 - umbral_sd * sd_ret)

    retorno_acum = close.pct_change(n_barras)

    rango = high - low
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(ventana_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd_ret"] = sd_ret
    out["banda_inferior"] = banda_inferior
    out["retorno_acum"] = retorno_acum
    out["rango"] = rango
    out["atr"] = atr
    out["rango_sobre_atr"] = rango / atr
    return out


def generate_signals(df, ventana_ma, umbral_sd, n_barras, exp_rango, hold_max):
    ind = indicators(df, ventana_ma, umbral_sd, n_barras, exp_rango, hold_max)
    close = df["close"]

    condicion_banda = close < ind["banda_inferior"]
    condicion_caida = ind["retorno_acum"] < 0
    condicion_rango = ind["rango_sobre_atr"] > exp_rango

    entries = (condicion_banda & condicion_caida & condicion_rango).fillna(False)

    condicion_vuelta_ma = close > ind["ma"]

    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    vuelta_ma_arr = condicion_vuelta_ma.fillna(False).to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if vuelta_ma_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_arr[i] and not exits_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits