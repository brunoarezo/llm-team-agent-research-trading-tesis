import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),      # dias historicos para la mediana del rango de sesion cash europea
    "m_media": (15, 90, "int"),      # barras 1h para la media movil de tendencia del gdaxi
    "k_umbral": (0.05, 0.4, "float"),# umbral de arrastre US, en multiplos del ATR% de 1h
    "s_atr_stop": (0.5, 2.5, "float"),# multiplo de ATR para el stop de cola nocturno
    "atr_periodo": (10, 30, "int"),  # periodo del ATR de 1h
}


def _core(df, n_rango, m_media, k_umbral, s_atr_stop, atr_periodo):
    """Calcula todas las series continuas intermedias usadas por indicators()
    y generate_signals(). Centralizado para que ambas funciones usen
    exactamente los mismos numeros y no se puedan desincronizar."""

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    idx = df.index
    hour = pd.Series(idx.hour, index=idx)

    is_close_bar = (hour == 17)   # barra 17:00-18:00 CET, cierre efectivo europeo
    is_open_bar = (hour == 9)     # barra 09:00-10:00 CET, apertura efectivo europea
    is_cash_hours = (hour >= 9) & (hour < 17)
    overnight = ~is_cash_hours

    # --- ATR(atr_periodo) de 1h, sin usar informacion futura ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()
    atr_pct = atr / close

    # --- Rango verdadero de la sesion europea en curso (proxy: 8h finales, ---
    # --- cubre aprox. 09:00-17:00 cuando se evalua en la barra de cierre) ---
    session_range = high.rolling("8h").max() - low.rolling("8h").min()

    # --- Mediana historica del rango diario de la sesion cash (ultimos N dias, ---
    # --- excluyendo el dia en curso), llevada a frecuencia horaria con ffill ---
    high_cash = high.where(is_cash_hours)
    low_cash = low.where(is_cash_hours)
    daily_high = high_cash.resample("1D").max()
    daily_low = low_cash.resample("1D").min()
    daily_range = daily_high - daily_low
    daily_range_median = daily_range.rolling(n_rango, min_periods=5).median().shift(1)
    rango_mediana_hist = daily_range_median.reindex(idx, method="ffill")

    # --- Proxy del arrastre del SP500: retorno del propio CFD gdaxi en las ---
    # --- 2 horas previas (aprox desde la apertura de contado de EEUU hasta ---
    # --- la barra de cierre europeo), normalizado por el ATR% ---
    ret_2h = close.pct_change(2)
    umbral_arrastre = k_umbral * atr_pct

    # --- Filtro de tendencia ---
    sma_m = close.rolling(m_media, min_periods=m_media).mean()

    # --- Referencia de entrada congelada en la barra de cierre, propagada ---
    # --- hacia adelante durante la noche (no usa informacion futura: solo ---
    # --- repite el ultimo valor conocido) ---
    entry_price_ref = close.where(is_close_bar).ffill()
    atr_entry_ref = atr.where(is_close_bar).ffill()
    stop_level = entry_price_ref - s_atr_stop * atr_entry_ref

    return {
        "hour": hour,
        "is_close_bar": is_close_bar,
        "is_open_bar": is_open_bar,
        "overnight": overnight,
        "atr": atr,
        "atr_pct": atr_pct,
        "session_range": session_range,
        "rango_mediana_hist": rango_mediana_hist,
        "ret_2h": ret_2h,
        "umbral_arrastre": umbral_arrastre,
        "sma_m": sma_m,
        "entry_price_ref": entry_price_ref,
        "stop_level": stop_level,
        "close": close,
    }


def indicators(df, n_rango, m_media, k_umbral, s_atr_stop, atr_periodo):
    c = _core(df, n_rango, m_media, k_umbral, s_atr_stop, atr_periodo)

    out = pd.DataFrame(index=df.index)
    out["session_range"] = c["session_range"]
    out["rango_mediana_hist"] = c["rango_mediana_hist"]
    out["atr"] = c["atr"]
    out["atr_pct"] = c["atr_pct"]
    out["ret_2h"] = c["ret_2h"]
    out["umbral_arrastre"] = c["umbral_arrastre"]
    out["sma_m"] = c["sma_m"]
    out["stop_level"] = c["stop_level"]
    return out


def generate_signals(df, n_rango, m_media, k_umbral, s_atr_stop, atr_periodo):
    c = _core(df, n_rango, m_media, k_umbral, s_atr_stop, atr_periodo)

    quiet_ok = c["session_range"] < c["rango_mediana_hist"]
    drift_ok = c["ret_2h"] > c["umbral_arrastre"]
    trend_ok = c["close"] > c["sma_m"]

    entries = c["is_close_bar"] & quiet_ok & drift_ok & trend_ok
    entries = entries.fillna(False).astype(bool)

    stop_triggered = c["close"] < c["stop_level"]
    exits = c["is_open_bar"] | (stop_triggered & c["overnight"])
    exits = exits.fillna(False).astype(bool)

    return entries, exits