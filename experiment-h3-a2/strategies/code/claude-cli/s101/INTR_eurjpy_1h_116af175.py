import pandas as pd
import numpy as np
import math

# Definicion estructural de las sesiones en horas UTC (no son parametros libres:
# son un hecho de calendario del mercado, no una perilla de ajuste de la senal).
TOKYO_START = 0    # apertura sesion asiatica (00:00 UTC)
TOKYO_END = 7       # fin sesion asiatica / apertura ventana europea (07:00 UTC)
EURO_START = 7      # apertura ventana europea (07:00 UTC)
EURO_END = 15        # cierre ventana europea (15:00 UTC)

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # periodo del ATR usado para normalizar el tramo asiatico
    "entry_k": (0.1, 3.0, "float"), # umbral de magnitud del flujo asiatico (en unidades de ATR)
    "n_larga": (20, 200, "int"),    # periodo de la media movil de tendencia estructural
    "hold_max": (2, 6, "int"),      # limite de barras en posicion dentro de la ventana europea
}


def _session_features(df, atr_n):
    """Construye, de forma estrictamente causal, las variables de sesion:
    apertura y minimo de la sesion asiatica, retorno acumulado normalizado
    al cierre de esa sesion, y contadores/mascaras de la ventana europea.
    Todo se calcula con datos hasta la barra actual y se propaga hacia
    adelante en el tiempo unicamente (ffill / cummin), nunca hacia atras.
    """
    idx = df.index
    hour = idx.hour
    date = pd.Series(idx.normalize(), index=idx)

    tokyo_mask = pd.Series((hour >= TOKYO_START) & (hour < TOKYO_END), index=idx)
    euro_mask = pd.Series((hour >= EURO_START) & (hour < EURO_END), index=idx)
    is_tokyo_last = pd.Series(hour == (TOKYO_END - 1), index=idx)
    is_euro_first = pd.Series(hour == EURO_START, index=idx)
    is_euro_last = pd.Series(hour == (EURO_END - 1), index=idx)

    # Apertura de la primera barra de la sesion asiatica, propagada hacia
    # adelante dentro del mismo dia (ffill: solo mira hacia atras para rellenar).
    tokyo_open_raw = df["open"].where(hour == TOKYO_START)
    tokyo_open = tokyo_open_raw.groupby(date).ffill()

    # Minimo acumulado (causal) de la sesion asiatica: cummin dentro del dia
    # usando solo las barras de la sesion asiatica; queda fijo una vez que
    # termina esa sesion y se propaga sin cambios durante la ventana europea.
    low_masked = df["low"].where(tokyo_mask, np.inf)
    tokyo_running_low = low_masked.groupby(date).cummin().replace(np.inf, np.nan)
    tokyo_low = tokyo_running_low.groupby(date).ffill()

    # Cierre de la ultima barra de la sesion asiatica, propagado hacia la ventana europea.
    close_tokyo_end = df["close"].where(is_tokyo_last).groupby(date).ffill()

    # ATR causal estandar (usa unicamente barras pasadas).
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # ATR/close medido en el instante del cierre de la sesion asiatica, propagado igual.
    atr_at_end = atr.where(is_tokyo_last).groupby(date).ffill()

    a_raw = np.log(close_tokyo_end / tokyo_open)
    norm = (atr_at_end / close_tokyo_end).replace(0, np.nan)
    a = a_raw / norm

    bars_since_euro_open = euro_mask.groupby(date).cumsum() - 1

    return {
        "date": date,
        "tokyo_mask": tokyo_mask,
        "euro_mask": euro_mask,
        "is_tokyo_last": is_tokyo_last,
        "is_euro_first": is_euro_first,
        "is_euro_last": is_euro_last,
        "tokyo_open": tokyo_open,
        "tokyo_low": tokyo_low,
        "close_tokyo_end": close_tokyo_end,
        "atr": atr,
        "a": a,
        "bars_since_euro_open": bars_since_euro_open,
    }


def indicators(df, atr_n, entry_k, n_larga, hold_max):
    feats = _session_features(df, atr_n)
    sma_larga = df["close"].rolling(n_larga, min_periods=n_larga).mean()

    out = pd.DataFrame(index=df.index)
    out["a"] = feats["a"]
    out["tokyo_open"] = feats["tokyo_open"]
    out["tokyo_low"] = feats["tokyo_low"]
    out["close_tokyo_end"] = feats["close_tokyo_end"]
    out["atr"] = feats["atr"]
    out["sma_larga"] = sma_larga
    out["bars_since_euro_open"] = feats["bars_since_euro_open"]
    out["entry_k_umbral"] = entry_k
    out["hold_max_barras"] = hold_max
    return out


def generate_signals(df, atr_n, entry_k, n_larga, hold_max):
    feats = _session_features(df, atr_n)
    sma_larga = df["close"].rolling(n_larga, min_periods=n_larga).mean()

    a_valid = feats["a"].notna()
    trend_ok = df["close"] > sma_larga

    # Entrada: una vez por dia, en la apertura de la ventana europea, si el
    # tramo asiatico fue comprador con magnitud suficiente y el regimen
    # estructural (tendencia larga) acompana el flujo.
    entries = feats["is_euro_first"] & a_valid & (feats["a"] > entry_k) & trend_ok
    entries = entries.fillna(False).astype(bool)

    # Salida: fin de la ventana europea (horizonte fijo), o reversion por
    # debajo del minimo de la sesion asiatica, o red de seguridad por
    # numero maximo de barras mantenidas.
    stop_hit = (df["close"] < feats["tokyo_low"]).fillna(False)
    horizon_hit = feats["bars_since_euro_open"] >= hold_max

    exits = feats["euro_mask"] & (feats["is_euro_last"] | stop_hit | horizon_hit)
    exits = exits.fillna(False).astype(bool)

    return entries, exits