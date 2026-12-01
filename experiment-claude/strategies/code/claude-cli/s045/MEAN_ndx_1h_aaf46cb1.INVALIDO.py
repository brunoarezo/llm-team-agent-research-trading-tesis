import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Compra de la absorcion de venta forzada en el Nasdaq (ndx, 1h)
#
# Tesis: un cierre en el extremo inferior del rango reciente es ambiguo -
# puede ser liquidacion forzada (recomprable) o revaluacion informada (no
# recomprable). Lo que distingue al vendedor forzado es la INTENSIDAD:
# actividad de tics anormalmente alta respecto a la misma hora UTC historica.
# Se exige ademas que el precio siga por encima de su media larga (no se
# compra la caida dentro de una tendencia bajista estructural, donde el
# vendedor si esta informado).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_rank": (10, 60, "int"),      # ventana de ranking de cierres / mediana de salida
    "pct_low": (0.05, 0.35, "float"),  # percentil inferior de posicion en el rango
    "k_vol": (1.1, 4.0, "float"),   # multiplo de la mediana horaria de volumen de tics
    "n_trend": (200, 800, "int"),   # ventana de la media larga (filtro de regimen)
    "k_stop": (1.0, 4.0, "float"),  # multiplo de ATR(24) para el stop
}

# Constantes fijas (no libres): no escalan posicion, solo fijan la mecanica
# temporal del setup, que el propio razonamiento acota a "horas".
_N_HIST = 60     # nro de observaciones historicas de la MISMA hora UTC usadas de base
_HOLD_BARS = 30  # barras maximas en posicion (~ el ciclo de absorcion, en horas)
_ATR_WIN = 24    # ventana de ATR


def _hourly_volume_ratio(volume, hour_of_day, n_hist):
    """Volumen de la barra actual / mediana de volumen de las n_hist barras
    PREVIAS que cayeron en la MISMA hora UTC (normalizacion de la
    estacionalidad intradia de la actividad de tics). Estrictamente causal:
    la mediana de cada hora se calcula sobre observaciones pasadas de esa
    misma hora y se desplaza un periodo (shift(1)) para excluir la barra
    actual de su propia base de comparacion.
    """
    ratio = pd.Series(np.nan, index=volume.index)
    min_p = max(5, n_hist // 4)
    for h in range(24):
        mask = (hour_of_day == h).values
        if not mask.any():
            continue
        sub = volume[mask]
        base = sub.rolling(n_hist, min_periods=min_p).median().shift(1)
        ratio[mask] = sub / base
    return ratio


def _core(df, n_rank, pct_low, k_vol, n_trend, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # (a) posicion del cierre dentro del rango de las ultimas n_rank barras,
    # sin cortes horarios (ventana simple sobre toda la serie).
    roll_min = close.rolling(n_rank, min_periods=n_rank).min()
    roll_max = close.rolling(n_rank, min_periods=n_rank).max()
    rng = (roll_max - roll_min).replace(0.0, np.nan)
    position = (close - roll_min) / rng

    # mediana de cierres de la misma ventana, usada como objetivo de salida
    median_close = close.rolling(n_rank, min_periods=n_rank).median()

    # (b) actividad de tics anomala respecto a la misma hora UTC
    hour_of_day = pd.Series(df.index.hour, index=df.index)
    vol_ratio = _hourly_volume_ratio(volume, hour_of_day, _N_HIST)

    # (c) filtro de regimen estructural: no comprar caidas en tendencia bajista
    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()
    uptrend = close > sma_trend

    # ATR(24) causal para el stop
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_WIN, min_periods=_ATR_WIN // 2).mean()

    extreme_low = position <= pct_low
    vol_spike = vol_ratio >= k_vol

    entries = (extreme_low & vol_spike & uptrend).fillna(False)

    # precio de entrada aproximado (cierre de la barra de senal; la ejecucion
    # real es a la apertura de t+1, decidida por el motor de backtest) y
    # barras transcurridas desde la ultima entrada, ambos calculados de forma
    # causal via forward-fill / cumcount.
    entry_price = close.where(entries).ffill()
    entry_count = entries.astype(int).cumsum()
    bars_since_entry = df.groupby(entry_count).cumcount()
    bars_since_entry = bars_since_entry.where(entry_count > 0, other=np.nan)

    stop_level = entry_price - k_stop * atr

    exit_reprice = (close > median_close).fillna(False)
    exit_stop = (close < stop_level).fillna(False)
    exit_time = (bars_since_entry >= _HOLD_BARS).fillna(False)

    exits = (exit_reprice | exit_stop | exit_time) & (entry_count > 0)
    exits = exits.fillna(False)

    return {
        "position": position,
        "vol_ratio": vol_ratio,
        "sma_trend": sma_trend,
        "median_close": median_close,
        "atr": atr,
        "entry_price": entry_price,
        "bars_since_entry": bars_since_entry,
        "stop_level": stop_level,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, n_rank, pct_low, k_vol, n_trend, k_stop):
    c = _core(df, n_rank, pct_low, k_vol, n_trend, k_stop)
    out = pd.DataFrame(
        {
            "position": c["position"],
            "vol_ratio": c["vol_ratio"],
            "sma_trend": c["sma_trend"],
            "median_close": c["median_close"],
            "atr": c["atr"],
            "entry_price": c["entry_price"],
            "bars_since_entry": c["bars_since_entry"],
            "stop_level": c["stop_level"],
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rank, pct_low, k_vol, n_trend, k_stop):
    c = _core(df, n_rank, pct_low, k_vol, n_trend, k_stop)
    entries = c["entries"].astype(bool)
    exits = c["exits"].astype(bool)
    return entries, exits