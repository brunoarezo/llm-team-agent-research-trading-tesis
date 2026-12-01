import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo_lento": (60, 130, "int"),
    "confirm_cierres": (2, 8, "int"),
    "factor_volumen": (1.0, 1.6, "float"),
    "periodo_rapido_div": (2, 5, "int"),
    "max_barras_pos": (30, 100, "int"),
}


def indicators(df, periodo_lento, confirm_cierres, factor_volumen, periodo_rapido_div, max_barras_pos):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    sma_lenta = close.rolling(periodo_lento, min_periods=periodo_lento).mean()

    periodo_rapido = max(3, periodo_lento // periodo_rapido_div)
    sma_rapida = close.rolling(periodo_rapido, min_periods=periodo_rapido).mean()

    vol_mediana = volume.rolling(100, min_periods=100).median()

    cierre_sobre_sma_lenta = (close > sma_lenta).astype(int)
    racha_sobre_sma_lenta = cierre_sobre_sma_lenta.groupby(
        (cierre_sobre_sma_lenta != cierre_sobre_sma_lenta.shift()).cumsum()
    ).cumsum()
    racha_sobre_sma_lenta = racha_sobre_sma_lenta.where(cierre_sobre_sma_lenta == 1, 0)

    cierre_bajo_sma_rapida = (close < sma_rapida).astype(int)
    racha_bajo_sma_rapida = cierre_bajo_sma_rapida.groupby(
        (cierre_bajo_sma_rapida != cierre_bajo_sma_rapida.shift()).cumsum()
    ).cumsum()
    racha_bajo_sma_rapida = racha_bajo_sma_rapida.where(cierre_bajo_sma_rapida == 1, 0)

    vela_alcista = (close > open_).astype(int)
    volumen_expandido = (volume > vol_mediana * factor_volumen).astype(int)

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["vol_mediana"] = vol_mediana
    out["racha_sobre_sma_lenta"] = racha_sobre_sma_lenta
    out["racha_bajo_sma_rapida"] = racha_bajo_sma_rapida
    out["vela_alcista"] = vela_alcista
    out["volumen_expandido"] = volumen_expandido
    return out


def generate_signals(df, periodo_lento, confirm_cierres, factor_volumen, periodo_rapido_div, max_barras_pos):
    ind = indicators(df, periodo_lento, confirm_cierres, factor_volumen, periodo_rapido_div, max_barras_pos)
    close = df["close"]

    condicion_racha = ind["racha_sobre_sma_lenta"] >= confirm_cierres
    condicion_volumen = ind["volumen_expandido"] == 1
    condicion_vela = ind["vela_alcista"] == 1

    entries = (condicion_racha & condicion_volumen & condicion_vela).fillna(False)

    salida_bajo_sma_lenta = close < ind["sma_lenta"]
    salida_racha_rapida = ind["racha_bajo_sma_rapida"] >= confirm_cierres

    exits_signal = (salida_bajo_sma_lenta | salida_racha_rapida).fillna(False)

    entries = entries.astype(bool)
    exits_signal = exits_signal.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_vals = entries.values
    exits_signal_vals = exits_signal.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if exits_signal_vals[i] or barras_en_posicion >= max_barras_pos:
                exits_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_vals[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits