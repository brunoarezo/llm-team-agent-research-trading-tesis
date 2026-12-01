import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_umbral": (0.3, 2.5, "float"),
    "atr_periodo": (5, 30, "int"),
    "hora_inicio": (6, 10, "int"),
    "hold_bars": (2, 10, "int"),
    "hora_cierre_europa": (14, 20, "int"),
}


def _sesion_asia_return(df, hora_inicio):
    hora = df.index.hour
    es_asia = (hora >= 0) & (hora < 7)
    fecha = df.index.normalize()

    close_asia = df["close"].where(es_asia)
    open_asia = df["open"].where(es_asia)

    grupo = close_asia.groupby(fecha).ffill()
    primer_open = open_asia.groupby(fecha).transform(
        lambda s: s.ffill().bfill() if False else s
    )
    # Construir apertura y cierre de la sesión asiática sin mirar al futuro:
    # apertura = primer valor open de la sesión asiática de ese día (fijo tras conocerse)
    open_por_dia = df["open"].where(es_asia).groupby(fecha).transform("first")
    close_por_dia_running = df["close"].where(es_asia).groupby(fecha).ffill()

    retorno_asia = (close_por_dia_running - open_por_dia) / open_por_dia

    # Este retorno solo queda "materializado y fijo" una vez cerrada la sesión
    # asiática (>= 07:00 UTC). Antes de eso, se propaga el último valor conocido
    # dentro de la propia sesión, pero se congela (shift) para no usar la barra
    # en curso al momento de decidir la entrada.
    retorno_asia_shift = retorno_asia.groupby(fecha).ffill().shift(1)
    return retorno_asia_shift


def indicators(df, k_umbral, atr_periodo, hora_inicio, hold_bars, hora_cierre_europa):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    retorno_asia = _sesion_asia_return(df, hora_inicio)

    umbral_abs = k_umbral * (atr / close.shift(1))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["retorno_asia_sesion"] = retorno_asia
    out["umbral_retorno"] = umbral_abs
    out["senal_fuerza"] = retorno_asia - umbral_abs
    return out


def generate_signals(df, k_umbral, atr_periodo, hora_inicio, hold_bars, hora_cierre_europa):
    ind = indicators(df, k_umbral, atr_periodo, hora_inicio, hold_bars, hora_cierre_europa)

    hora = df.index.index if False else df.index.hour
    es_barra_apertura_londres = hora == hora_inicio

    condicion_direccional = ind["senal_fuerza"] > 0

    entries = (es_barra_apertura_londres & condicion_direccional).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    idx_entradas = np.where(entries.values)[0]
    low_vals = df["low"].values
    close_vals = df["close"].values
    hora_vals = df.index.hour.values

    for i in idx_entradas:
        stop_nivel = low_vals[i]
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_idx = None
        for j in range(i + 1, n):
            if close_vals[j] < stop_nivel:
                salida_idx = j
                break
            if j >= limite_tiempo:
                salida_idx = j
                break
            if hora_vals[j] >= hora_cierre_europa:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = n - 1
        exits.iloc[salida_idx] = True

    return entries, exits