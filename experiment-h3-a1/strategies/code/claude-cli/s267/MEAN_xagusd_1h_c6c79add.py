import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla": (20, 120, "int"),      # ventana para el percentil de eficiencia tics/desplazamiento
    "decil": (0.05, 0.30, "float"), # percentil inferior de eficiencia que dispara la entrada
    "ma_n": (10, 50, "int"),        # periodo de la SMA de referencia de precio
    "hold_max": (5, 40, "int"),     # barras máximas de permanencia en la posición
}


def indicators(df, ancla, decil, ma_n, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"].replace(0, np.nan)

    # Eficiencia: desplazamiento absoluto por unidad de actividad (tics/volumen de la barra).
    # Valor bajo => mucha actividad, poco desplazamiento => barrido de liquidez, no flujo direccional.
    efficiency = (close - open_).abs() / volume

    # Umbral causal: percentil "decil" de la eficiencia dentro de la ventana de las últimas
    # `ancla` barras (rolling, sin centrar, termina en la barra actual).
    eff_threshold = efficiency.rolling(ancla, min_periods=ancla).quantile(decil)

    sma_ref = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["efficiency"] = efficiency
    out["eff_threshold"] = eff_threshold
    out["sma_ref"] = sma_ref
    out["dist_to_sma"] = close - sma_ref
    return out


def generate_signals(df, ancla, decil, ma_n, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ancla, decil, ma_n, hold_max)
    efficiency = ind["efficiency"]
    eff_threshold = ind["eff_threshold"]
    sma_ref = ind["sma_ref"]

    low_efficiency = efficiency <= eff_threshold
    bearish_bar = close < open_
    below_ref = close < sma_ref

    entries = (low_efficiency & bearish_bar & below_ref).fillna(False)

    # Salida por reversión: el precio recupera la referencia de SMA.
    exit_reversion = (close >= sma_ref).fillna(False)

    # Salida por tiempo máximo de permanencia (hold_max barras desde la entrada),
    # calculada de forma causal contando barras dentro de cada segmento entre entradas.
    entry_id = entries.cumsum()
    bars_since_entry = entries.groupby(entry_id).cumcount()
    exit_hold = (entry_id > 0) & (bars_since_entry >= hold_max)

    exits = (exit_reversion | exit_hold).fillna(False)

    return entries, exits