import pandas as pd
import numpy as np

# Constantes estructurales de sesión (no son hiperparámetros libres: fijan la
# definición de mercado, no se optimizan).
ASIAN_START_HOUR = 0          # apertura de la ventana asiática (hora UTC del índice)
LONDON_SESSION_END_HOUR = 16  # fin de la sesión europea (hora UTC del índice)

PARAM_SPACE = {
    "asian_end_hour": (4, 10, "int"),       # fin de ventana asiática / inicio de Londres
    "compresion_max": (0.15, 0.70, "float"),  # (rango_alto-rango_bajo)/ATR_diario máximo admitido
    "atr_period": (5, 30, "int"),           # periodo (en días) del ATR diario de referencia
    "n_barras_europeas": (1, 6, "int"),     # nº de barras europeas donde se admite ruptura
    "hold_bars": (2, 12, "int"),            # barras que se mantiene la posición tras entrar
}


def _rango_asiatico_y_atr(df, asian_end_hour, atr_period):
    """Calcula rango_alto, rango_bajo (rango asiático) y ATR diario, todo
    usando únicamente información ya cerrada en el momento en que se expone."""
    hour = df.index.hour
    day = pd.Series(df.index.normalize(), index=df.index)

    # --- ATR diario, conocido solo con datos de días COMPLETOS anteriores ---
    daily = df[["high", "low", "close"]].resample("D").agg(
        {"high": "max", "low": "min", "close": "last"}
    )
    daily = daily.dropna(how="any")
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()
    # shift(1): el ATR usado durante el día D solo usa información hasta D-1,
    # nunca el high/low del propio día D (que aún no está cerrado).
    atr_daily_known = atr_daily.shift(1)
    atr_map = atr_daily_known.reindex(day.values)
    atr_diario = pd.Series(atr_map.values, index=df.index)

    # --- Rango asiático: máximo/mínimo de las barras (ya cerradas) de la
    # ventana asiática de cada día. Solo se expone (deja de ser NaN) a partir
    # de la primera barra POSTERIOR al cierre de la ventana asiática. ---
    mask_asian = hour < asian_end_hour
    high_masked = df["high"].where(mask_asian)
    low_masked = df["low"].where(mask_asian)
    asian_high_day = high_masked.groupby(day).transform("max")
    asian_low_day = low_masked.groupby(day).transform("min")

    disponible = ~mask_asian
    rango_alto = asian_high_day.where(disponible)
    rango_bajo = asian_low_day.where(disponible)

    return rango_alto, rango_bajo, atr_diario


def indicators(df, asian_end_hour, compresion_max, atr_period, n_barras_europeas, hold_bars):
    rango_alto, rango_bajo, atr_diario = _rango_asiatico_y_atr(df, asian_end_hour, atr_period)
    compresion_ratio = (rango_alto - rango_bajo) / atr_diario

    out = pd.DataFrame(index=df.index)
    out["rango_alto"] = rango_alto
    out["rango_bajo"] = rango_bajo
    out["atr_diario"] = atr_diario
    out["compresion_ratio"] = compresion_ratio
    return out


def generate_signals(df, asian_end_hour, compresion_max, atr_period, n_barras_europeas, hold_bars):
    ind = indicators(df, asian_end_hour, compresion_max, atr_period, n_barras_europeas, hold_bars)
    rango_alto = ind["rango_alto"]
    compresion_ratio = ind["compresion_ratio"]

    hour = df.index.hour
    day = pd.Series(df.index.normalize(), index=df.index)

    comprimido = compresion_ratio < compresion_max  # NaN -> False automáticamente
    ventana_europea = (hour >= asian_end_hour) & (hour < asian_end_hour + n_barras_europeas)

    ruptura = (
        ventana_europea
        & comprimido
        & rango_alto.notna()
        & (df["close"] > rango_alto)
    )

    # Solo la primera ruptura del día cuenta.
    cum_rupturas = ruptura.groupby(day).cumsum()
    primera_ruptura = ruptura & (cum_rupturas == 1)

    # Entrada en la apertura de la barra siguiente al cierre de ruptura.
    entradas_candidatas = primera_ruptura.shift(1, fill_value=False)

    n = len(df)
    close_vals = df["close"].to_numpy()
    rango_alto_vals = rango_alto.to_numpy()
    hour_vals = df.index.hour.to_numpy()
    entradas_arr = entradas_candidatas.to_numpy().copy()
    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            ra = rango_alto_vals[i]
            ruptura_fallida = (not np.isnan(ra)) and (close_vals[i] < ra)
            fin_sesion = hour_vals[i] >= LONDON_SESSION_END_HOUR
            tiempo_cumplido = barras_en_posicion >= hold_bars
            if ruptura_fallida or fin_sesion or tiempo_cumplido:
                salidas_arr[i] = True
                en_posicion = False

        if not en_posicion and entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0
        elif en_posicion and entradas_arr[i]:
            # Ya había una posición abierta: no se permite una segunda entrada.
            entradas_arr[i] = False

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)
    return entradas, salidas