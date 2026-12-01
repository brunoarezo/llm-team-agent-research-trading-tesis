import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 23, "int"),      # hora UTC aproximada del cierre de Comex/NY (se ancla a la barra 2h que la contiene)
    "sma_n": (10, 60, "int"),            # ventana de la SMA de régimen de impulso
    "atr_n": (5, 30, "int"),             # ventana del ATR
    "max_caida_dia": (0.3, 3.0, "float"),# umbral de caída intradía permitida, en múltiplos de ATR
    "hold_bars": (1, 8, "int"),          # nº de barras 2h que se mantiene la posición overnight
}

_SESSION_BARS = 12  # 24h / 2h = barras por día, fijo (no es parámetro libre)


def indicators(df, hora_cierre, sma_n, atr_n, max_caida_dia, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # retorno "de la sesión en curso" ya materializado: diferencia frente al cierre
    # de la misma franja horaria de la sesión anterior (solo barras cerradas)
    day_change = close - close.shift(_SESSION_BARS)
    day_change_in_atr = day_change / atr.replace(0, np.nan)

    hour_bin = (int(hora_cierre) // 2) * 2
    is_close_bar = (df.index.hour == hour_bin).astype(int)

    return pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "day_change": day_change,
            "day_change_in_atr": day_change_in_atr,
            "is_close_bar": is_close_bar,
        },
        index=df.index,
    )


def generate_signals(df, hora_cierre, sma_n, atr_n, max_caida_dia, hold_bars):
    close = df["close"]
    ind = indicators(df, hora_cierre, sma_n, atr_n, max_caida_dia, hold_bars)

    sma = ind["sma"]
    atr = ind["atr"]
    day_change = ind["day_change"]
    is_close_bar = ind["is_close_bar"].astype(bool)

    regimen_ok = close > sma
    no_liquidacion = day_change >= (-max_caida_dia * atr)

    # condición evaluada en la propia barra de cierre de NY (solo datos hasta esa barra)
    trigger = is_close_bar & regimen_ok & no_liquidacion
    trigger = trigger.fillna(False)

    # entrada: apertura de la barra siguiente al cierre de NY
    entries = trigger.shift(1, fill_value=False)
    # salida: hold_bars barras después de la entrada (reapertura asiática/europea)
    exits = trigger.shift(1 + int(hold_bars), fill_value=False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits