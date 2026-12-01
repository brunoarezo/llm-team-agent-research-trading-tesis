import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_vol": (10, 100, "int"),
    "umbral_caida": (1.0, 3.0, "float"),
    "cierre_min": (0.3, 0.9, "float"),
    "hold_bars": (1, 10, "int"),
}


def _session_first_bar_mask(df):
    # Marca True en la primera barra de cada sesión (cambia la fecha calendario
    # respecto de la barra previa). La primera fila del dataframe también
    # cuenta como "primera barra de sesión" y queda excluida.
    dates = pd.Series(df.index.date, index=df.index)
    is_first = dates != dates.shift(1)
    is_first.iloc[0] = True
    return is_first


def indicators(df, ventana_vol, umbral_caida, cierre_min, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Retorno low-to-open dentro de la propia barra (extensión bajista intrabarra).
    ret_open_low = (low - open_) / open_

    # Volatilidad de referencia: desvío típico de los retornos close-to-close
    # de las ventana_vol barras PREVIAS (shift(1) evita usar la barra actual).
    close_ret = close.pct_change()
    vol_std = close_ret.rolling(ventana_vol).std().shift(1)

    umbral_nivel = -umbral_caida * vol_std

    # Fracción del rango de la barra en la que cerró (0 = en el low, 1 = en el high).
    bar_range = (high - low).replace(0, np.nan)
    recovery_ratio = (close - low) / bar_range

    # Volumen medio de referencia (tics), también excluyendo la barra actual.
    avg_volume = volume.rolling(ventana_vol).mean().shift(1)

    is_first_bar = _session_first_bar_mask(df)

    out = pd.DataFrame(
        {
            "ret_open_low": ret_open_low,
            "vol_std": vol_std,
            "umbral_nivel": umbral_nivel,
            "recovery_ratio": recovery_ratio,
            "volume": volume,
            "avg_volume": avg_volume,
            "is_first_bar": is_first_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_vol, umbral_caida, cierre_min, hold_bars):
    ind = indicators(df, ventana_vol, umbral_caida, cierre_min, hold_bars)

    open_ = df["open"]
    close = df["close"]

    caida_extrema = ind["ret_open_low"] < ind["umbral_nivel"]
    cierre_firme = ind["recovery_ratio"] >= cierre_min
    tics_contraidos = ind["volume"] < ind["avg_volume"]
    no_primera_barra = ind["is_first_bar"] < 0.5

    valid = ind["vol_std"].notna() & ind["avg_volume"].notna() & ind["recovery_ratio"].notna()

    entries = caida_extrema & cierre_firme & tics_contraidos & no_primera_barra & valid
    entries = entries.fillna(False)

    n = len(df)
    idx_array = np.arange(n)

    # Índice posicional de la última entrada observada hasta cada barra (inclusive).
    entry_pos = pd.Series(np.where(entries.values, idx_array, np.nan), index=df.index)
    last_entry_pos = entry_pos.ffill()
    had_entry = last_entry_pos.notna()

    bars_since_entry = pd.Series(idx_array, index=df.index) - last_entry_pos

    # Open de la barra de absorción que originó la posición abierta más reciente.
    entry_open = open_.where(entries).ffill()

    hold_cumplido = had_entry & (bars_since_entry >= hold_bars)
    recupero_open = had_entry & (close >= entry_open)

    exits = (hold_cumplido | recupero_open).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits