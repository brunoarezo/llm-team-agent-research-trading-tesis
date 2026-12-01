import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (5, 60, "int"),
    "close_hour": (0, 23, "int"),
    "open_hour": (0, 23, "int"),
    "hold_bars": (6, 72, "int"),
}


def indicators(df, sma_n, close_hour, open_hour, hold_bars):
    # Media móvil causal: solo usa el cierre de la barra actual y barras
    # anteriores ya cerradas (rolling con min_periods=sma_n evita ventanas
    # incompletas).
    sma = df["close"].rolling(window=sma_n, min_periods=sma_n).mean()
    trend_strength = df["close"] - sma

    hour = df.index.hour
    is_close_hour = pd.Series((hour == close_hour).astype(int), index=df.index)
    is_open_hour = pd.Series((hour == open_hour).astype(int), index=df.index)

    out = pd.DataFrame(
        {
            "sma": sma,
            "trend_strength": trend_strength,
            "is_close_hour": is_close_hour,
            "is_open_hour": is_open_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, close_hour, open_hour, hold_bars):
    close = df["close"]
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    hour = df.index.hour
    is_close_hour = pd.Series(hour == close_hour, index=df.index)
    is_open_hour = pd.Series(hour == open_hour, index=df.index)

    # Filtro de tendencia estructural: solo se cobra la prima overnight si
    # el mercado cierra por encima de su media móvil de barras ya cerradas.
    trend_up = close > sma

    # Entrada: última barra completa de la sesión de contado (hora de cierre
    # de Tokio, parametrizada porque desconocemos la zona horaria exacta del
    # feed) y filtro de tendencia activo. Todo se evalúa con datos de la
    # propia barra y barras previas: nada de información futura.
    entries = (is_close_hour & trend_up & sma.notna()).fillna(False)

    # --- Cálculo causal de "barras desde la última entrada" ---
    n = len(df)
    idx_arr = np.arange(n)
    entries_np = entries.to_numpy()

    last_entry_idx_raw = np.where(entries_np, idx_arr, -1)
    last_entry_idx = pd.Series(last_entry_idx_raw, index=df.index)
    last_entry_idx = last_entry_idx.replace(-1, np.nan).ffill()  # solo hacia adelante con info pasada

    has_entry = last_entry_idx.notna()
    bars_since_entry = pd.Series(np.nan, index=df.index)
    bars_since_entry.loc[has_entry] = (
        idx_arr[has_entry.to_numpy()] - last_entry_idx.loc[has_entry].to_numpy()
    )

    # Salida: primera barra de la sesión siguiente tras la reapertura...
    hold_exit = pd.Series(False, index=df.index)
    hold_exit.loc[has_entry] = bars_since_entry.loc[has_entry] >= hold_bars

    # ...o como máximo hold_bars barras después de la entrada, lo que ocurra
    # antes (failsafe por si la reapertura tarda más de lo normal, p.ej.
    # festivos o fines de semana largos).
    exits_raw = (is_open_hour | hold_exit).fillna(False)

    # Evita que la propia barra de entrada dispare también la salida.
    same_bar_as_entry = has_entry & (bars_since_entry == 0)
    exits = (exits_raw & ~same_bar_as_entry).fillna(False)

    return entries, exits