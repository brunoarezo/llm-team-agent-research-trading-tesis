import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (20, 120, "int"),
    "umbral_atr": (0.2, 1.5, "float"),
    "hold_bars": (3, 15, "int"),
}


def _building_blocks(df, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Día calendario y día de la semana de cada barra: se derivan únicamente
    # del propio índice de la barra, sin mirar filas futuras.
    day = pd.Series(df.index.date, index=df.index)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)

    # Primera barra de cada jornada: compara con la barra ANTERIOR (shift(1)),
    # nunca con la siguiente. Es causal.
    is_new_day = day.ne(day.shift(1))
    is_monday_open = is_new_day & (dayofweek == 0)

    # Variación de precio respecto al cierre anterior. En la primera barra del
    # lunes, close.shift(1) es precisamente el último cierre del viernes.
    price_change = close.diff()

    # ATR(atr_period) con True Range clásico, solo con datos pasados/actuales.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Referencia al cierre del viernes: se fija solo en la barra de apertura
    # del lunes y se arrastra hacia adelante con ffill (nunca bfill), por lo
    # que en cada barra posterior solo usa información ya conocida.
    friday_close_raw = prev_close.where(is_monday_open)
    friday_close_ref = friday_close_raw.ffill()

    return {
        "dayofweek": dayofweek,
        "is_monday_open": is_monday_open,
        "price_change": price_change,
        "atr": atr,
        "friday_close_ref": friday_close_ref,
    }


def indicators(df, atr_period, umbral_atr, hold_bars):
    blocks = _building_blocks(df, atr_period)

    out = pd.DataFrame(index=df.index)
    out["price_change"] = blocks["price_change"]
    out["atr"] = blocks["atr"]
    out["atr_threshold"] = umbral_atr * blocks["atr"]
    out["friday_close_ref"] = blocks["friday_close_ref"]
    out["is_monday_open"] = blocks["is_monday_open"].astype(int)
    # hold_bars no altera los indicadores continuos (solo el desfase de la
    # salida temporal), pero se declara para cumplir el contrato de firma.
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, atr_period, umbral_atr, hold_bars):
    close = df["close"]
    blocks = _building_blocks(df, atr_period)

    is_monday_open = blocks["is_monday_open"]
    price_change = blocks["price_change"]
    atr = blocks["atr"]
    friday_close_ref = blocks["friday_close_ref"]
    dayofweek = blocks["dayofweek"]

    # Entrada: primera barra del lunes, con caída que supera umbral_atr*ATR.
    entries = (
        is_monday_open
        & (price_change < 0)
        & (price_change.abs() > umbral_atr * atr)
    )
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: se desplaza la propia señal de entrada hacia
    # adelante un número fijo de barras (hold_bars). shift(n>0) solo usa
    # valores pasados de 'entries', por lo que sigue siendo causal y
    # aproxima el cierre en la última barra del martes.
    exits_time = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: el precio recupera el cierre del viernes, evaluado
    # solo mientras estamos dentro de la ventana lunes/martes.
    early_exit = dayofweek.isin([0, 1]) & (close >= friday_close_ref)
    early_exit = early_exit.fillna(False)

    exits = (exits_time | early_exit).fillna(False).astype(bool)

    return entries, exits