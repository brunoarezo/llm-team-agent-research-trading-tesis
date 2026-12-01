import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ini": (10, 22, "int"),
    "ventana_horas": (1, 4, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "ma_largo": (20, 100, "int"),
    "hold_max": (2, 12, "int"),
}

# Ventana fija (no optimizable) para estimar la volatilidad horaria reciente:
# un día de barras de 1h es suficiente para capturar el régimen de volatilidad
# sin diluirlo en historia demasiado larga.
_VOL_WIN = 24


def _hours_in_window(hora_ini, ventana_horas):
    return [(hora_ini + i) % 24 for i in range(ventana_horas)]


def indicators(df, hora_ini, ventana_horas, k_sigma, ma_largo, hold_max):
    close = df["close"]
    open_ = df["open"]

    # Retorno intrabarra (close/open - 1), conocido en el cierre de la barra.
    ret = close / open_ - 1.0

    # Volatilidad horaria reciente, calculada SOLO con barras pasadas
    # (se excluye la barra actual desplazando la serie de retornos un
    # paso antes de aplicar la ventana móvil), evitando que la propia
    # caída que se está evaluando infle su umbral.
    vol = ret.shift(1).rolling(window=_VOL_WIN, min_periods=_VOL_WIN).std()

    # Filtro estructural: media móvil larga de cierres.
    ma = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    # Umbral de caída anormal (negativo).
    umbral_caida = -k_sigma * vol

    # Marca horaria de la ventana de cierre europeo (hora del servidor).
    horas_validas = _hours_in_window(hora_ini, ventana_horas)
    en_ventana = df.index.hour.isin(horas_validas)
    en_ventana = pd.Series(en_ventana, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["ma_largo"] = ma
    out["umbral_caida"] = umbral_caida
    out["en_ventana"] = en_ventana.astype(float)
    return out


def generate_signals(df, hora_ini, ventana_horas, k_sigma, ma_largo, hold_max):
    ind = indicators(df, hora_ini, ventana_horas, k_sigma, ma_largo, hold_max)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    n = len(df)

    # Condición cruda, decidida con datos disponibles al cierre de la barra t:
    # (1) barra dentro de la ventana horaria de liquidación europea,
    # (2) caída anormal frente a la volatilidad reciente (usa solo vol pasada),
    # (3) cierre por encima de la media larga (no comprar en ruptura bajista).
    raw_entry = (
        (ind["en_ventana"] > 0.5)
        & (ind["ret"] < ind["umbral_caida"])
        & (df["close"] > ind["ma_largo"])
    ).to_numpy()
    raw_entry = np.nan_to_num(raw_entry, nan=0.0).astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = -np.inf
    bars_held = 0

    for t in range(1, n):
        if not in_position:
            # La señal de la barra anterior (t-1), ya cerrada, dispara
            # la entrada en la apertura de la barra actual (t).
            if raw_entry[t - 1]:
                entries[t] = True
                in_position = True
                entry_high = high[t]
                bars_held = 0
        else:
            bars_held += 1
            reversion_lograda = close[t] > entry_high
            tiempo_agotado = bars_held >= hold_max
            if reversion_lograda or tiempo_agotado:
                exits[t] = True
                in_position = False
                entry_high = -np.inf
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits