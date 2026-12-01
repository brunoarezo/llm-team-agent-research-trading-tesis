import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),            # 0=lunes ... 4=viernes
    "n_prev": (3, 20, "int"),                # barras cerradas previas para medir el impulso
    "umbral_prev": (-0.02, 0.03, "float"),   # umbral de retorno acumulado previo (evita comprar recorrido)
    "hold_bars": (2, 15, "int"),             # barras en posicion (4h => aprox 1-2 dias en el centro del rango)
    "take_frac": (0.5, 4.0, "float"),        # multiplo del ATR20 para el take profit
}

HORA_APERTURA_EUROPA = 8  # hora fija de arranque de la sesion europea, no es parametro libre


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, dia_entrada, n_prev, umbral_prev, hold_bars, take_frac):
    close = df["close"]

    ret_prev = close.shift(1) / close.shift(1 + n_prev) - 1.0

    tr = _true_range(df)
    atr20 = tr.rolling(20, min_periods=20).mean()

    idx = df.index
    es_dia_hora = pd.Series(
        (idx.dayofweek == dia_entrada) & (idx.hour == HORA_APERTURA_EUROPA),
        index=idx,
    )

    out = pd.DataFrame(index=idx)
    out["ret_prev"] = ret_prev
    out["atr20"] = atr20
    out["es_ventana_entrada"] = es_dia_hora.astype(float)
    return out


def generate_signals(df, dia_entrada, n_prev, umbral_prev, hold_bars, take_frac):
    ind = indicators(df, dia_entrada, n_prev, umbral_prev, hold_bars, take_frac)
    close = df["close"]
    idx = df.index
    n = len(df)

    ret_prev = ind["ret_prev"]
    atr20 = ind["atr20"]
    es_ventana = ind["es_ventana_entrada"] == 1.0

    entry_cond = es_ventana & (ret_prev < umbral_prev) & ret_prev.notna() & atr20.notna()

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    en_posicion = False
    barras_en_pos = 0
    precio_entrada = np.nan
    atr_entrada = np.nan

    entry_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr20.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            ret_desde_entrada = close_arr[i] - precio_entrada
            take_hit = (not math.isnan(atr_entrada)) and (
                ret_desde_entrada > take_frac * atr_entrada
            )
            tiempo_cumplido = barras_en_pos >= hold_bars
            if take_hit or tiempo_cumplido:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
                precio_entrada = np.nan
                atr_entrada = np.nan
                continue

        if (not en_posicion) and entry_arr[i]:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_pos = 0
            precio_entrada = close_arr[i]
            atr_entrada = atr_arr[i]

    return entries, exits