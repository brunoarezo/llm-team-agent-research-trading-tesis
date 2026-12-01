import pandas as pd
import numpy as np

# Hora UTC de cierre de la ventana americana: usada como límite de salida
# forzada de la posición si no se ha cerrado antes por recuperación de nivel
# o por tope de barras. No es un parámetro libre porque no condiciona ni la
# entrada ni el umbral de salida, solo acota el horizonte máximo del día.
AMERICAN_SESSION_END_HOUR = 21

PARAM_SPACE = {
    "h_open": (5, 10, "int"),     # hora UTC de la apertura europea (Fráncfort/Londres ~7-8h)
    "k": (1, 6, "int"),           # nº de barras tras la apertura donde se admite la entrada
    "atr_n": (5, 30, "int"),      # periodo del ATR usado para normalizar el desplazamiento
    "umbral": (0.5, 3.0, "float"),# múltiplo de ATR que define el desplazamiento "extremo"
    "hold_max": (2, 12, "int"),   # nº máximo de barras en posición
}


def indicators(df, h_open, k, atr_n, umbral, hold_max):
    hour = pd.Series(df.index.hour, index=df.index)
    date = df.index.date

    # Precio de apertura europea: valor de "open" en la barra de hora h_open,
    # propagado hacia adelante SOLO dentro del mismo día calendario (ffill,
    # nunca bfill), de modo que en cada barra usamos únicamente información
    # ya conocida en ese instante.
    open_flag = (hour == h_open)
    europe_open_raw = pd.Series(np.where(open_flag, df["open"].values, np.nan), index=df.index)
    europe_open = europe_open_raw.groupby(date).ffill()

    # Horas transcurridas desde la apertura europea, solo definidas una vez
    # que la barra de apertura de ese día ya ha ocurrido.
    hours_since_open = (hour - h_open).astype(float)
    hours_since_open = hours_since_open.where(europe_open.notna())

    # ATR causal: usa el cierre previo (shift(1)), nunca información futura.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Desplazamiento normalizado desde la apertura europea.
    r = (df["close"] - europe_open) / atr

    out = pd.DataFrame(
        {
            "europe_open": europe_open,
            "atr": atr,
            "r": r,
            "hours_since_open": hours_since_open,
        },
        index=df.index,
    )
    return out


def generate_signals(df, h_open, k, atr_n, umbral, hold_max):
    ind = indicators(df, h_open, k, atr_n, umbral, hold_max)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hours = df.index.hour
    dates = df.index.date
    closes = df["close"].values
    r_vals = ind["r"].values
    hso_vals = ind["hours_since_open"].values
    eo_vals = ind["europe_open"].values

    n = len(df)

    in_position = False
    entry_date = None
    bars_held = 0
    europe_open_level = None
    entered_today = set()

    for i in range(n):
        date_i = dates[i]
        hour_i = hours[i]

        if in_position:
            bars_held += 1
            recovered = closes[i] >= europe_open_level
            session_end = hour_i >= AMERICAN_SESSION_END_HOUR
            different_day = date_i != entry_date

            if recovered or bars_held >= hold_max or session_end or different_day:
                exits.iloc[i] = True
                in_position = False
                europe_open_level = None
                entry_date = None
        else:
            if date_i not in entered_today:
                hso = hso_vals[i]
                r_val = r_vals[i]
                if not np.isnan(hso) and 1 <= hso <= k:
                    if not np.isnan(r_val) and r_val < -umbral:
                        entries.iloc[i] = True
                        in_position = True
                        bars_held = 0
                        europe_open_level = eo_vals[i]
                        entry_date = date_i
                        entered_today.add(date_i)

    return entries, exits