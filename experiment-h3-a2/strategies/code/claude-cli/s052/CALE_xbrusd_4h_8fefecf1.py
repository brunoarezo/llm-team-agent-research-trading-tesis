import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes (dayofweek de pandas)
    "hora_entrada": (0, 20, "int"),    # hora mínima (UTC) de la barra de entrada
    "sma_filtro": (10, 100, "int"),    # periodo de la SMA de régimen
    "hold_bars": (2, 30, "int"),       # barras de 4h que se mantiene la posición
    "stop_atr": (0.5, 4.0, "float"),   # múltiplo de ATR(14) para el stop
}


def indicators(df, dia_entrada, hora_entrada, sma_filtro, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # SMA de régimen (solo información pasada)
    sma = close.rolling(window=sma_filtro, min_periods=sma_filtro).mean()

    # ATR(14) clásico, usando el cierre previo (sin lookahead)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "sma_filtro": sma,
            "atr14": atr,
            "dayofweek": dow,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, hora_entrada, sma_filtro, hold_bars, stop_atr):
    ind = indicators(df, dia_entrada, hora_entrada, sma_filtro, hold_bars, stop_atr)
    close = df["close"]
    low = df["low"]

    sma = ind["sma_filtro"]
    atr = ind["atr14"]
    dow = ind["dayofweek"]
    hour = ind["hour"]

    # Barras candidatas: día de la semana objetivo, hora mínima alcanzada,
    # régimen alcista (cierre por encima de la SMA) e indicadores ya formados.
    candidatas = (
        (dow == dia_entrada)
        & (hour >= hora_entrada)
        & (close > sma)
        & sma.notna()
        & atr.notna()
    )

    # Nos quedamos solo con la PRIMERA barra candidata de cada fecha
    # (la cadencia semanal solo produce un día objetivo por semana).
    fechas = pd.Series(df.index.date, index=df.index)
    orden_en_dia = candidatas.groupby(fechas).cumsum()
    candidatas_primera = candidatas & (orden_en_dia == 1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    precio_stop = None

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr.values
    cand_vals = candidatas_primera.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if low_vals[i] <= precio_stop or barras_en_posicion >= hold_bars:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_stop = None
            continue

        if cand_vals[i]:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_posicion = 0
            precio_stop = close_vals[i] - stop_atr * atr_vals[i]

    return entries, exits