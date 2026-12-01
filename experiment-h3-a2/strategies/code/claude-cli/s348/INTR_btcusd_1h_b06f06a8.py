import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (22, 25, "int"),       # se usa mod 24; rango 22..25 -> horas 22,23,0,1 UTC
    "retorno_umbral": (0.003, 0.02, "float"),
    "hold_bars": (3, 10, "int"),
    "take_frac": (0.5, 3.0, "float"),
}


def _hour_of_day(index):
    return index.hour


def indicators(df, hora_entrada, retorno_umbral, hold_bars, take_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hora_real = int(hora_entrada) % 24

    hours = _hour_of_day(df.index)
    es_hora_entrada = pd.Series(hours == hora_real, index=df.index)

    # Retorno del bloque americano del dia anterior: desde cierre de barra 14:00 UTC
    # hasta cierre de barra 21:00 UTC. Usamos close en la barra de las 14:00 (close
    # de esa vela, ya cerrada en el momento en que avanza el tiempo) como referencia
    # de inicio, y close en la barra de las 21:00 como referencia de fin.
    close_14 = close.where(hours == 14).ffill()
    close_21 = close.where(hours == 21).ffill()

    retorno_bloque_americano = (close_21 - close_14) / close_14

    # Ese retorno queda "fijo" (por ffill) hasta que se recalcule al día siguiente;
    # se usa tal cual en la barra de entrada porque ambos puntos (14:00 y 21:00) ya
    # cerraron antes de llegar a la ventana 22:00-02:00 UTC.

    true_range = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_24 = true_range.rolling(window=24, min_periods=24).mean()

    retorno_acumulado_entrada = close.pct_change(periods=1)

    out = pd.DataFrame({
        "hora": hours,
        "es_hora_entrada": es_hora_entrada,
        "retorno_bloque_americano": retorno_bloque_americano,
        "atr_24": atr_24,
    }, index=df.index)
    return out


def generate_signals(df, hora_entrada, retorno_umbral, hold_bars, take_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hora_real = int(hora_entrada) % 24
    hours = _hour_of_day(df.index)

    close_14 = close.where(hours == 14).ffill()
    close_21 = close.where(hours == 21).ffill()
    retorno_bloque_americano = (close_21 - close_14) / close_14

    # Desplazamos una barra para asegurar que el retorno del bloque americano
    # usado en la decisión corresponde al bloque YA CERRADO antes de la barra
    # de entrada (evita usar el valor que se actualiza en la misma barra 21:00).
    retorno_bloque_americano_cerrado = retorno_bloque_americano.shift(1)

    es_hora_entrada = pd.Series(hours == hora_real, index=df.index)

    venta_americana_fuerte = retorno_bloque_americano_cerrado < -abs(retorno_umbral)

    entries = (es_hora_entrada & venta_americana_fuerte).fillna(False)

    true_range = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_24 = true_range.rolling(window=24, min_periods=24).mean()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    atr_vals = atr_24.values

    for i in entry_idx:
        entry_price = close_vals[i]
        atr_val = atr_vals[i]
        exit_i = min(i + int(hold_bars), n - 1)

        if np.isnan(atr_val) or atr_val <= 0:
            exits.iloc[exit_i] = True
            continue

        take_level = entry_price + take_frac * atr_val
        hit = False
        for j in range(i + 1, exit_i + 1):
            if close_vals[j] >= take_level:
                exits.iloc[j] = True
                hit = True
                break
        if not hit:
            exits.iloc[exit_i] = True

    return entries, exits