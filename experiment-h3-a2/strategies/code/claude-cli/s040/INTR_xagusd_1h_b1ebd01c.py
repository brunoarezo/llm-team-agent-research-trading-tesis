import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_corte": (8, 13, "int"),     # hora UTC de cierre de la barra que marca el fin de la mañana europea
    "n_manana": (2, 8, "int"),        # número de barras horarias de la mañana europea a acumular
    "k_atr": (0.3, 2.5, "float"),     # múltiplo del ATR20 que debe superar el movimiento de la mañana
    "hold_bars": (1, 6, "int"),       # barras máximas en posición tras la entrada
    "hora_salida": (13, 18, "int"),   # hora UTC de cierre de la barra que marca el fin del solapamiento Londres-NY
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_corte, n_manana, k_atr, hold_bars, hora_salida):
    close = df["close"]
    volume = df["volume"]

    # Movimiento absoluto de precio acumulado en las n_manana barras cerradas más recientes.
    cambio_manana = close - close.shift(n_manana)

    # ATR de 20 barras (usando solo barras ya cerradas).
    tr = _true_range(df)
    atr20 = tr.rolling(20, min_periods=20).mean()
    umbral_atr = k_atr * atr20

    # Volumen (tics) acumulado en la misma ventana de la mañana.
    vol_sum = volume.rolling(n_manana, min_periods=n_manana).sum()

    # Mediana del volumen acumulado en el mismo tramo horario (hora_corte) de las últimas 20 sesiones.
    mask_corte = df.index.hour == hora_corte
    vol_median20 = pd.Series(np.nan, index=df.index)
    if mask_corte.any():
        vol_sub = vol_sum.loc[mask_corte]
        median_sub = vol_sub.rolling(20, min_periods=5).median()
        vol_median20.loc[mask_corte] = median_sub.values

    out = pd.DataFrame(
        {
            "cambio_manana": cambio_manana,
            "atr20": atr20,
            "umbral_atr": umbral_atr,
            "vol_sum": vol_sum,
            "vol_median20": vol_median20,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_corte, n_manana, k_atr, hold_bars, hora_salida):
    ind = indicators(df, hora_corte, n_manana, k_atr, hold_bars, hora_salida)

    mask_corte = df.index.hour == hora_corte

    direccion_ok = ind["cambio_manana"] > 0
    magnitud_ok = ind["cambio_manana"] > ind["umbral_atr"]
    volumen_ok = ind["vol_sum"] > ind["vol_median20"]

    senal_bruta = (mask_corte & direccion_ok & magnitud_ok & volumen_ok).fillna(False)

    # La entrada se materializa en la barra siguiente al corte (todo lo demás son barras cerradas).
    entries = senal_bruta.shift(1).fillna(False).astype(bool)

    hours = df.index.hour.values
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        max_pos = min(pos + hold_bars, n - 1)
        ventana_horas = hours[pos: max_pos + 1]
        salida_rel = np.where(ventana_horas == hora_salida)[0]
        if len(salida_rel) > 0:
            exit_pos = pos + salida_rel[0]
        else:
            exit_pos = max_pos
        exits.iloc[exit_pos] = True

    return entries, exits