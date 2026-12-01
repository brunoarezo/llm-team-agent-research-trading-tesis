import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.10, 0.50, "float"),   # cierre debe quedar en el cuartil/mitad inferior del rango de la barra
    "mult_vol": (1.0, 4.0, "float"),          # múltiplo de la mediana de volumen de últimas barras
    "n_dias": (10, 60, "int"),                # ventana (en días) para la mediana de volumen de referencia
    "hold_barras": (1, 5, "int"),             # nº de barras de la sesión siguiente que se mantiene la posición
}


def _ultima_barra_sesion(df):
    """
    Marca como True las barras que corresponden a la última barra de la sesión
    regular (último tramo horario de negociación). Se determina únicamente a
    partir de la hora del propio timestamp de la barra (información ya
    disponible en el momento de la barra), sin mirar ninguna barra futura:
    para datos horarios de sesión regular de EE.UU. (09:30-16:00), la última
    barra horaria arranca a las 15:00 (hora local del índice).
    """
    horas = df.index.hour
    return horas == 15


def indicators(df, umbral_cierre, mult_vol, n_dias, hold_barras):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rango = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / rango  # posición del cierre dentro del rango de la barra, en [0,1]

    bar_return = (close - open_) / open_.replace(0.0, np.nan)

    is_last_bar = _ultima_barra_sesion(df)

    # Mediana de volumen de referencia, calculada SOLO con últimas-barras pasadas
    # (se excluye la barra actual con shift(1) antes de usarla como referencia).
    last_bar_vol = volume.where(is_last_bar)
    last_bar_vol_only = last_bar_vol.dropna()
    min_periods = max(2, n_dias // 2)
    vol_mediana_hist = (
        last_bar_vol_only.rolling(n_dias, min_periods=min_periods).median().shift(1)
    )
    vol_mediana_ref = vol_mediana_hist.reindex(df.index)

    volume_ratio = volume / vol_mediana_ref.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    out["is_last_bar"] = is_last_bar.astype(float)
    out["vol_mediana_ref"] = vol_mediana_ref
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, umbral_cierre, mult_vol, n_dias, hold_barras):
    ind = indicators(df, umbral_cierre, mult_vol, n_dias, hold_barras)

    condicion_debilidad = (ind["bar_return"] < 0) & (ind["close_position"] < umbral_cierre)
    condicion_volumen = ind["volume_ratio"] >= mult_vol

    entries = (ind["is_last_bar"] == 1.0) & condicion_debilidad & condicion_volumen
    entries = entries.fillna(False)

    # Salida: hold_barras barras después de la entrada (la primera sesión siguiente,
    # usa únicamente entradas pasadas desplazadas hacia adelante -> sin lookahead).
    exits = entries.shift(hold_barras)
    exits = exits.fillna(False).astype(bool)

    return entries, exits