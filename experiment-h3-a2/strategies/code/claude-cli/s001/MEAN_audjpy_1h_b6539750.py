import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (10, 35, "int"),          # N: media/banda de reversión y objetivo de salida
    "k_std": (0.5, 3.0, "float"),          # K: desviaciones (de retornos) para la banda inferior
    "max_bars": (3, 15, "int"),            # M: barras máximas en posición (salida temporal)
    "asian_range_mult": (0.8, 2.0, "float"),  # múltiplo del rango asiático mediano exigido
    "trend_ma_period": (100, 300, "int"),  # filtro de tendencia estructural
}


def _asian_session_stats(df):
    """
    Calcula, de forma causal, el rango (high-low) y el mínimo de la sesión
    asiática (00:00-07:00 CET, se asume que el índice ya está en esa hora
    local) acumulados hasta cada barra, y los mantiene constantes (ffill)
    una vez terminada la sesión. También calcula la mediana del rango de la
    sesión asiática de los últimos 20 días, usando SOLO días anteriores al
    día en curso (shift(1)) para evitar cualquier fuga intradía.
    """
    high = df["high"]
    low = df["low"]

    hour = df.index.hour
    asian_mask = hour < 7

    high_asian = high.where(asian_mask)
    low_asian = low.where(asian_mask)

    day_key = df.index.normalize()

    run_high_asian = high_asian.groupby(day_key).cummax().ffill()
    run_low_asian = low_asian.groupby(day_key).cummin().ffill()

    asian_range = run_high_asian - run_low_asian
    asian_low = run_low_asian

    # Serie diaria del rango ya finalizado (constante tras las 07:00).
    daily_range = asian_range.resample("D").last()
    # Mediana de los últimos 20 días ANTERIORES al día actual (shift(1)),
    # para que ningún valor de "hoy" entre en su propia mediana.
    daily_median_prev = daily_range.shift(1).rolling(20, min_periods=5).median()
    asian_range_median = daily_median_prev.reindex(df.index, method="ffill")

    return asian_range, asian_range_median, asian_low


def indicators(df, ma_period, k_std, max_bars, asian_range_mult, trend_ma_period):
    close = df["close"]

    returns = close.pct_change()
    ma_close = close.rolling(ma_period, min_periods=ma_period).mean()
    returns_std = returns.rolling(ma_period, min_periods=ma_period).std()

    # Banda inferior: MA menos K desviaciones típicas de retornos, aplicadas
    # como desplazamiento porcentual sobre la propia media móvil.
    lower_band = ma_close * (1.0 - k_std * returns_std)

    trend_ma = close.rolling(trend_ma_period, min_periods=trend_ma_period).mean()

    asian_range, asian_range_median, asian_low = _asian_session_stats(df)

    out = pd.DataFrame(
        {
            "ma_close": ma_close,
            "returns_std": returns_std,
            "lower_band": lower_band,
            "trend_ma": trend_ma,
            "asian_range": asian_range,
            "asian_range_median": asian_range_median,
            "asian_low": asian_low,
        },
        index=df.index,
    )
    # max_bars y asian_range_mult no alteran estos indicadores continuos,
    # solo se usan para construir las señales en generate_signals.
    return out


def generate_signals(df, ma_period, k_std, max_bars, asian_range_mult, trend_ma_period):
    ind = indicators(df, ma_period, k_std, max_bars, asian_range_mult, trend_ma_period)
    close = df["close"]

    hour = df.index.hour
    entry_window = (hour >= 7) & (hour < 10)

    required_cols = [
        "ma_close", "returns_std", "lower_band", "trend_ma",
        "asian_range", "asian_range_median", "asian_low",
    ]
    valid = ind[required_cols].notna().all(axis=1)

    price_cond = close < ind["lower_band"]
    range_cond = ind["asian_range"] > (asian_range_mult * ind["asian_range_median"])
    trend_cond = close > ind["trend_ma"]

    entries = entry_window & valid & price_cond & range_cond & trend_cond
    entries = entries.fillna(False)

    n = len(df)
    idx_arr = np.arange(n)

    # Última posición (índice entero) en la que hubo una entrada, propagada
    # solo hacia adelante (causal): sirve para medir barras transcurridas
    # desde la entrada y para "congelar" el mínimo asiático de esa entrada.
    entry_pos_raw = np.where(entries.values, idx_arr, -1)
    last_entry_pos = pd.Series(entry_pos_raw, index=df.index).replace(-1, np.nan).ffill()
    has_had_entry = last_entry_pos.notna()

    bars_since_entry = idx_arr - last_entry_pos.values

    locked_asian_low = ind["asian_low"].where(entries).ffill()

    reversion_exit = (close >= ind["ma_close"]) & has_had_entry
    time_exit = pd.Series(bars_since_entry >= max_bars, index=df.index) & has_had_entry
    stop_exit = (close < locked_asian_low) & has_had_entry

    exits = (reversion_exit | time_exit | stop_exit).fillna(False)

    return entries, exits