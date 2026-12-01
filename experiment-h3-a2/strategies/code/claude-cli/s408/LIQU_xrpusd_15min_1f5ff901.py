import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_pct": (100, 1500, "int"),
    "umbral_caida": (0.005, 0.05, "float"),
    "umbral_recup": (0.2, 0.7, "float"),
    "hold_bars": (2, 12, "int"),
    "take_pct": (0.005, 0.05, "float"),
}


def indicators(df, vent_pct, umbral_caida, umbral_recup, hold_bars, take_pct):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low) / close
    caida = (low - open_) / open_
    rango_high_low = (high - low).replace(0.0, np.nan)
    recup = (close - low) / rango_high_low
    recup = recup.fillna(0.0)

    # Percentil del rango usando solo historia pasada (ventana móvil, sin centrar)
    min_periodos = max(10, vent_pct // 10)
    umbral_rango = rango.rolling(window=vent_pct, min_periods=min_periodos).quantile(0.98)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["caida"] = caida
    out["recup"] = recup
    out["umbral_rango"] = umbral_rango
    return out


def generate_signals(df, vent_pct, umbral_caida, umbral_recup, hold_bars, take_pct):
    ind = indicators(df, vent_pct, umbral_caida, umbral_recup, hold_bars, take_pct)

    rango = ind["rango"]
    caida = ind["caida"]
    recup = ind["recup"]
    umbral_rango = ind["umbral_rango"]

    low = df["low"]
    close = df["close"]
    high = df["high"]

    condicion_cascada = (
        (rango > umbral_rango)
        & (caida < -umbral_caida)
        & (recup > umbral_recup)
        & umbral_rango.notna()
    )

    # La señal se genera en la barra i (cerrada); la entrada efectiva ocurre en
    # la apertura de la barra i+1, lo que el motor de backtest interpreta a
    # partir de esta señal booleana alineada con el índice de la barra i.
    entries = condicion_cascada.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.flatnonzero(entries.to_numpy())

    low_vals = low.to_numpy()
    high_vals = high.to_numpy()
    close_vals = close.to_numpy()

    for pos in entry_idx_positions:
        entry_pos = pos + 1  # la entrada real ocurre en la barra siguiente
        if entry_pos >= n:
            continue
        nivel_invalidacion = low_vals[pos]
        precio_entrada_aprox = df["open"].to_numpy()[entry_pos]
        objetivo_take = precio_entrada_aprox * (1.0 + take_pct)

        limite = min(entry_pos + hold_bars, n - 1)
        salida_pos = limite  # por defecto, salida temporal al cierre de hold_bars
        for j in range(entry_pos, limite + 1):
            if low_vals[j] < nivel_invalidacion:
                salida_pos = j
                break
            if high_vals[j] >= objetivo_take:
                salida_pos = j
                break

        exits.iloc[salida_pos] = True

    return entries, exits