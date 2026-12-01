import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 17, "int"),
    "umbral_ret": (0.10, 1.50, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 4, "int"),
}


def _daily_return_so_far(df):
    """Retorno acumulado de la jornada hasta el cierre de la barra anterior,
    usando solo información ya conocida (sin datos futuros)."""
    day = df.index.normalize()
    day_open = df["open"].groupby(day).transform("first")
    # retorno acumulado hasta el cierre de la barra actual
    ret_hasta_barra_actual = (df["close"] - day_open) / day_open
    # lo desplazamos una barra para reflejar "hasta el cierre de la barra anterior"
    ret_hasta_barra_anterior = ret_hasta_barra_actual.groupby(day).shift(1)
    return ret_hasta_barra_anterior


def _daily_atr(df, atr_n):
    """ATR diario clásico (Wilder-like con media móvil simple) calculado sobre
    barras diarias reconstruidas a partir de las barras intradía, usando solo
    información pasada (shift(1) sobre el ATR diario ya cerrado)."""
    day = df.index.normalize()
    daily_high = df["high"].groupby(day).transform("max")
    daily_low = df["low"].groupby(day).transform("min")
    daily_close = df["close"].groupby(day).transform("last")

    # Construimos una serie diaria única (una fila por día) para el rolling
    daily_df = pd.DataFrame({
        "high": daily_high,
        "low": daily_low,
        "close": daily_close,
    })
    daily_df = daily_df.groupby(day).first()

    prev_close = daily_df["close"].shift(1)
    tr = pd.concat([
        daily_df["high"] - daily_df["low"],
        (daily_df["high"] - prev_close).abs(),
        (daily_df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_diario = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    # El ATR de "hoy" solo puede usar información de días completos anteriores
    atr_diario_shifted = atr_diario.shift(1)

    # Mapeamos el ATR diario (ya desplazado) a cada barra intradía de ese día
    atr_mapeado = day.map(atr_diario_shifted)
    return pd.Series(atr_mapeado.values, index=df.index)


def indicators(df, hora_entrada, umbral_ret, atr_n, hold_bars):
    ret_intradia = _daily_return_so_far(df)
    atr_diario = _daily_atr(df, atr_n)

    # Normalizamos el retorno intradía en unidades de ATR diario (en %)
    atr_pct = atr_diario / df["close"].groupby(df.index.normalize()).transform("first")
    ret_normalizado = ret_intradia / atr_pct

    es_hora_entrada = (df.index.hour == hora_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_intradia"] = ret_intradia
    out["atr_diario"] = atr_diario
    out["atr_pct"] = atr_pct
    out["ret_normalizado"] = ret_normalizado
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, hora_entrada, umbral_ret, atr_n, hold_bars):
    ind = indicators(df, hora_entrada, umbral_ret, atr_n, hold_bars)

    es_hora = df.index.hour == hora_entrada
    condicion_ret = ind["ret_normalizado"] < -umbral_ret

    entries = (es_hora & condicion_ret).fillna(False)
    entries = entries.astype(bool)

    # Salida hold_bars barras después de la entrada (misma sesión, cierre de barra)
    n = len(df)
    pos_entrada = np.flatnonzero(entries.to_numpy())
    exits = np.zeros(n, dtype=bool)

    day_codes = df.index.normalize().to_numpy()

    for idx in pos_entrada:
        idx_salida = idx + hold_bars
        if idx_salida >= n:
            continue
        # Solo permitimos la salida programada si sigue siendo el mismo día
        # (no se mantiene overnight); si el día cambia antes, se sale en la
        # última barra disponible de esa misma jornada.
        if day_codes[idx_salida] == day_codes[idx]:
            exits[idx_salida] = True
        else:
            # buscar la última barra del mismo día que la entrada
            j = idx
            while j + 1 < n and day_codes[j + 1] == day_codes[idx]:
                j += 1
            exits[j] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits