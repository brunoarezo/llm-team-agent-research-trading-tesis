import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_inicio": (0, 3, "int"),
    "dia_fin": (1, 4, "int"),
    "umbral_apertura": (0.0005, 0.03, "float"),
    "ma_tendencia": (10, 220, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, dia_inicio, dia_fin, umbral_apertura, ma_tendencia, hold_bars):
    close = df["close"]
    open_ = df["open"]

    dow = df.index.weekday
    dias_objetivo = (dow >= dia_inicio) & (dow <= dia_fin)
    es_dia_objetivo = pd.Series(dias_objetivo, index=df.index)

    fecha = df.index.date
    fecha_series = pd.Series(fecha, index=df.index)
    es_primera_barra = fecha_series != fecha_series.shift(1)
    es_primera_barra.iloc[0] = True

    ret_primera_barra = (close - open_) / open_

    ma = close.rolling(ma_tendencia, min_periods=ma_tendencia).mean()

    barra_del_dia = pd.Series(np.arange(len(df)), index=df.index)
    inicio_dia = barra_del_dia.where(es_primera_barra).ffill()
    orden_en_dia = barra_del_dia - inicio_dia

    out = pd.DataFrame(index=df.index)
    out["es_dia_objetivo"] = es_dia_objetivo
    out["es_primera_barra"] = es_primera_barra
    out["ret_primera_barra"] = ret_primera_barra
    out["ma_tendencia"] = ma
    out["orden_en_dia"] = orden_en_dia
    return out


def generate_signals(df, dia_inicio, dia_fin, umbral_apertura, ma_tendencia, hold_bars):
    ind = indicators(df, dia_inicio, dia_fin, umbral_apertura, ma_tendencia, hold_bars)
    close = df["close"]

    condicion_entrada = (
        ind["es_primera_barra"]
        & ind["es_dia_objetivo"]
        & (ind["ret_primera_barra"] > -umbral_apertura)
        & (close > ind["ma_tendencia"])
    )

    entries = condicion_entrada.fillna(False)

    fecha = df.index.date
    fecha_series = pd.Series(fecha, index=df.index)
    es_ultima_barra = fecha_series != fecha_series.shift(-1)
    es_ultima_barra.iloc[-1] = True

    n = len(df)
    exits = pd.Series(False, index=df.index)

    idx_entradas = np.where(entries.values)[0]
    fecha_arr = fecha_series.values
    ultima_arr = es_ultima_barra.values

    for i in idx_entradas:
        objetivo = i + hold_bars
        j = objetivo if objetivo < n else n - 1
        while j > i and fecha_arr[j] != fecha_arr[i]:
            j -= 1
        if j <= i:
            j = i
            while j < n - 1 and not ultima_arr[j] and fecha_arr[j] == fecha_arr[i]:
                j += 1
        exits.iloc[j] = True

    return entries, exits