import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 16, "int"),
    "hora_salida": (16, 21, "int"),
    "umbral_rango": (0.3, 1.5, "float"),
    "atr_periodo": (10, 40, "int"),
}


def _build_intermedios(df, atr_periodo):
    """Construye, de forma estrictamente causal (sin mirar al futuro),
    el ATR, el rango de la sesión asiática y el open de la primera
    barra europea, todos alineados con el índice de df."""

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    hour = df.index.hour
    day = df.index.normalize()

    # --- ATR(atr_periodo): solo mira hacia atrás (rolling + shift(1)) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    # --- Rango de la sesion asiatica (barras 00:00-05:00 UTC, cierran a las 06:00) ---
    # Se usa cummax/cummin (operadores estrictamente causales dentro de cada dia)
    # y NO un transform sobre todo el grupo: un transform("max") habria
    # difundido el maximo/minimo del dia completo hacia atras, filtrando
    # informacion de barras futuras dentro de la propia sesion asiatica.
    is_asia = (hour >= 0) & (hour <= 5)
    asia_high_masked = high.where(is_asia)
    asia_low_masked = low.where(is_asia)

    asia_high_running = asia_high_masked.groupby(day).cummax()
    asia_low_running = asia_low_masked.groupby(day).cummin()

    # A partir de la barra 06:00 la sesion asiatica ya cerro por completo;
    # el ffill (acotado a cada dia) mantiene ese valor ya conocido, nunca
    # adelanta valores que aun no existen.
    asia_high_final = asia_high_running.groupby(day).ffill()
    asia_low_final = asia_low_running.groupby(day).ffill()

    asia_rango = asia_high_final - asia_low_final
    # Antes de la barra 05:00 el rango todavia esta incompleto (parcial);
    # se marca como no disponible para que no se use en una senal.
    asia_completa = hour >= 6
    asia_rango = asia_rango.where(asia_completa)

    # --- Open de la primera barra europea (07:00 UTC) ---
    # Se toma el open de esa unica barra cerrada y se mantiene constante
    # (ffill dentro del dia) desde esa barra en adelante; antes de las
    # 07:00 es NaN, por lo que nunca se usa informacion posterior.
    is_europe_open_bar = hour == 7
    europe_open_masked = open_.where(is_europe_open_bar)
    europe_open = europe_open_masked.groupby(day).ffill()
    europe_open = europe_open.where(hour >= 7)

    # --- Ratio rango asiatico / ATR, punto a punto, sin agregados globales ---
    atr_seguro = atr.replace(0, np.nan)
    ratio_rango_atr = asia_rango / atr_seguro

    return atr, asia_rango, europe_open, ratio_rango_atr


def indicators(df, hora_entrada, hora_salida, umbral_rango, atr_periodo):
    atr, asia_rango, europe_open, ratio_rango_atr = _build_intermedios(df, atr_periodo)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asia_rango"] = asia_rango
    out["europe_open"] = europe_open
    out["ratio_rango_atr"] = ratio_rango_atr
    out["close_menos_europe_open"] = df["close"] - europe_open
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_rango, atr_periodo):
    atr, asia_rango, europe_open, ratio_rango_atr = _build_intermedios(df, atr_periodo)

    close = df["close"]
    hour = df.index.hour

    rango_valido = asia_rango.notna() & ratio_rango_atr.notna()
    europe_valido = europe_open.notna()

    condicion_rango_estrecho = rango_valido & (ratio_rango_atr < umbral_rango)
    condicion_alcista = europe_valido & (close > europe_open)

    es_barra_entrada = hour == hora_entrada
    entries = es_barra_entrada & condicion_rango_estrecho & condicion_alcista
    entries = entries.fillna(False)

    es_barra_salida = hour == hora_salida
    salida_anticipada = (
        europe_valido
        & (hour > hora_entrada)
        & (hour < hora_salida)
        & (close < europe_open)
    )

    exits = es_barra_salida | salida_anticipada
    exits = exits.fillna(False)

    return entries, exits