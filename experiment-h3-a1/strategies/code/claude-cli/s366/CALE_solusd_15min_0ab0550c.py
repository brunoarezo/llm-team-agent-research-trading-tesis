import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 6, "int"),
    "n_barras_debilidad": (4, 40, "int"),
    "hold_barras": (4, 60, "int"),
    "umbral_tp": (0.5, 4.0, "float"),
    "atr_periodo": (50, 150, "int"),
}


def indicators(df, dia_entrada, n_barras_debilidad, hold_barras, umbral_tp, atr_periodo):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_acumulado = close.pct_change(n_barras_debilidad)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    dow = df.index.dayofweek
    es_dia_entrada = pd.Series(dow == dia_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_acumulado"] = ret_acumulado
    out["atr"] = atr
    out["es_dia_entrada"] = es_dia_entrada
    return out


def generate_signals(df, dia_entrada, n_barras_debilidad, hold_barras, umbral_tp, atr_periodo):
    ind = indicators(df, dia_entrada, n_barras_debilidad, hold_barras, umbral_tp, atr_periodo)
    close = df["close"]

    es_dia_entrada = ind["es_dia_entrada"]
    debilidad_previa = ind["ret_acumulado"] < 0

    # Una sola barra por semana: la primera barra del día elegido tras no estar
    # ya en ese día (evita disparar en todas las barras intradía del mismo día).
    es_primer_tramo_dia = es_dia_entrada & (~es_dia_entrada.shift(1).fillna(False))

    entries = (es_primer_tramo_dia & debilidad_previa).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    atr = ind["atr"]

    entry_idx = -1
    entry_price = np.nan
    pos_abierta = False

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if pos_abierta:
            barras_transcurridas = i - entry_idx
            atr_entrada = atr_arr[entry_idx]
            ret_desde_entrada = (close_arr[i] - entry_price) / entry_price if entry_price else 0.0

            tp_tocado = False
            if not np.isnan(atr_entrada) and entry_price:
                umbral_precio = umbral_tp * (atr_entrada / entry_price)
                tp_tocado = ret_desde_entrada >= umbral_precio

            if barras_transcurridas >= hold_barras or tp_tocado:
                exits_arr[i] = True
                pos_abierta = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if (not pos_abierta) and entries_arr[i]:
            pos_abierta = True
            entry_idx = i
            entry_price = close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits