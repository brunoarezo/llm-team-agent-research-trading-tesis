import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 40, "int"),
    "k_atr": (0.2, 1.0, "float"),
    "stop_pct": (0.003, 0.02, "float"),
}


def indicators(df, atr_period, k_atr, stop_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    minute_of_day = df.index.hour * 60 + df.index.minute

    # --- ATR(atr_period) causal: solo usa la barra actual y anteriores ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    # --- Cierre de referencia de la barra de 15:30 UTC del día anterior ---
    # Se marca el close solo en las barras de 15:30 UTC y se propaga hacia
    # delante con ffill(). ffill() SOLO copia valores pasados hacia barras
    # futuras (nunca al revés), así que en cualquier barra del día siguiente
    # -incluida la de 07:00- el valor disponible es el de la última barra de
    # 15:30 ya cerrada, nunca el de una barra que todavía no existe.
    close_at_1530 = close.where((df.index.hour == 15) & (df.index.minute == 30))
    ref_close_prev_day = close_at_1530.ffill()

    # --- Close de la última barra antes de las 07:00 UTC ---
    # Es simplemente la barra inmediatamente anterior a la actual (shift(1)),
    # que en la barra de 07:00 corresponde a la barra de 06:30: información
    # ya cerrada y disponible antes de que abra la barra de entrada.
    pre_entry_close = close.shift(1)

    # Retorno nocturno en puntos (mismas unidades que el ATR), comparando
    # solo información ya conocida en el momento de evaluar la barra de 07:00.
    overnight_return = pre_entry_close - ref_close_prev_day

    entry_bar_mask = (df.index.hour == 7) & (df.index.minute == 0)
    entry_signal_raw = entry_bar_mask & (overnight_return < -k_atr * atr)

    # Precio de entrada: se fija en el open de la barra de 07:00 cuando hay
    # señal, y se propaga (ffill) solo dentro del mismo día calendario. ffill
    # únicamente arrastra un valor ya observado hacia barras posteriores del
    # mismo día, nunca lo trae desde el futuro.
    entry_price_raw = open_.where(entry_signal_raw)
    entry_price = entry_price_raw.groupby(df.index.date).ffill()

    stop_level = entry_price * (1 - stop_pct)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ref_close_prev_day"] = ref_close_prev_day
    out["pre_entry_close"] = pre_entry_close
    out["overnight_return"] = overnight_return
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    out["minute_of_day"] = minute_of_day
    return out


def generate_signals(df, atr_period, k_atr, stop_pct):
    ind = indicators(df, atr_period, k_atr, stop_pct)
    close = df["close"]

    entry_bar_mask = (df.index.hour == 7) & (df.index.minute == 0)
    exit_time_mask = (df.index.hour == 11) & (df.index.minute == 0)

    valid = ind["overnight_return"].notna() & ind["atr"].notna()
    entries = entry_bar_mask & valid & (ind["overnight_return"] < -k_atr * ind["atr"])

    # Ventana en la que puede estar viva la posición intradía: desde la
    # barra de entrada (07:00) hasta la de cierre (11:00), ambas incluidas.
    in_session_window = (ind["minute_of_day"] >= 7 * 60) & (ind["minute_of_day"] <= 11 * 60)

    stop_hit = (
        in_session_window
        & ind["entry_price"].notna()
        & (close < ind["stop_level"])
    )

    exits = exit_time_mask | stop_hit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits