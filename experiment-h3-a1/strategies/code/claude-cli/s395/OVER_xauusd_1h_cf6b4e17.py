import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 300, "int"),
    "hold_bars": (1, 10, "int"),
    "usar_filtro": (0, 1, "int"),
    "entry_hour": (0, 23, "int"),
}


def indicators(df, ma_len, hold_bars, usar_filtro, entry_hour):
    close = df["close"]

    # Media móvil causal del cierre (solo usa barras pasadas, min_periods evita
    # producir un valor antes de tener suficiente historia).
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    # Día de la semana y hora de cada barra: se derivan exclusivamente del
    # propio índice de la barra actual, nunca de barras futuras.
    dow = pd.Series(df.index.dayofweek, index=df.index)   # viernes == 4
    hour = pd.Series(df.index.hour, index=df.index)

    is_friday = (dow == 4)
    is_entry_hour = (hour == entry_hour)
    is_friday_entry_bar = is_friday & is_entry_hour

    weak_close = close < ma

    out = pd.DataFrame(
        {
            "ma": ma,
            "dow": dow,
            "hour": hour,
            "is_friday_entry_bar": is_friday_entry_bar.astype(float),
            "weak_close": weak_close.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, hold_bars, usar_filtro, entry_hour):
    close = df["close"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    # Identificación de la barra de entrada del viernes usando únicamente el
    # calendario de la propia barra (día de la semana + hora fija de
    # referencia). No se usa shift(-1), ni max()/last() sobre el día, ni
    # ninguna comparación con la barra siguiente: así se evita cualquier
    # dependencia de información posterior a la barra actual.
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    is_friday_entry_bar = (dow == 4) & (hour == entry_hour)

    if usar_filtro == 1:
        weak_close = close < ma
        entries = is_friday_entry_bar & weak_close
    else:
        entries = is_friday_entry_bar.copy()

    entries = entries.fillna(False).astype(bool)

    # Salida incondicional por tiempo: se mantiene el hueco de fin de semana
    # (la barra siguiente a la entrada ya es la reapertura, porque no hay
    # barras durante el cierre de mercado) más 'hold_bars' barras de arrastre
    # tras la reapertura. Se construye desplazando la señal de entrada hacia
    # ADELANTE en el tiempo (shift positivo), lo que solo usa información ya
    # conocida en el pasado, nunca futura.
    exits = entries.shift(hold_bars + 1, fill_value=False).astype(bool)

    return entries, exits