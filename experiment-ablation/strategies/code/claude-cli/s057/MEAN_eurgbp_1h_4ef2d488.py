import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_friday_bars": (4, 12, "int"),
    "atr_period": (8, 30, "int"),
    "lookback_weeks": (20, 78, "int"),
    "quartile": (0.15, 0.40, "float"),
    "hold_bars": (8, 30, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, n_friday_bars, atr_period, lookback_weeks, quartile, hold_bars):
    idx = df.index
    dow = idx.dayofweek  # Monday=0 ... Sunday=6, Friday=4

    atr = _atr(df, atr_period)

    is_friday = pd.Series(dow == 4, index=idx)

    # Rolling min low y close dentro de la ventana de las ultimas n_friday_bars
    # barras, solo relevante en viernes (evaluado bar-a-bar, sin mirar al futuro).
    roll_min_low = df["low"].rolling(n_friday_bars, min_periods=n_friday_bars).min()

    # Desplazamiento en unidades de ATR: qué tan pegado quedó el close al minimo
    # reciente. Solo tiene sentido interpretativo en la ultima barra del viernes,
    # pero se calcula para toda la serie sin fuga de información (todo pasado).
    d = (df["close"] - roll_min_low) / atr

    # Marca de "ultima barra de viernes": el dow cambia en la barra siguiente
    # (o es el final de la serie). Usamos comparación con el dow desplazado
    # hacia adelante en el tiempo real ya transcurrido: dow.shift(-1) miraria
    # al futuro, así que en su lugar detectamos el cambio de dia usando el dow
    # de la barra anterior vs la actual, marcando la barra donde el dia ANTERIOR
    # era viernes y el actual ya no lo es (esa es la primera barra tras el cierre
    # semanal, es decir apertura de domingo/lunes). Para "d" solo miramos hacia
    # atras por lo que no hace falta shift negativo.
    prev_dow = pd.Series(dow, index=idx).shift(1)
    is_first_bar_after_friday = (prev_dow == 4) & (dow != 4)

    # Valor de d congelado en la ultima barra de viernes: propagamos hacia
    # adelante (ffill) el ultimo d calculado durante el viernes, usando solo
    # informacion ya conocida en cada instante (ffill no usa el futuro).
    d_friday_close = d.where(is_friday).ffill()

    # Umbral de cuartil inferior calculado sobre una ventana movil de
    # lookback_weeks*5 dias aprox de barras horarias del propio d_friday_close,
    # shift(1) para no incluir la barra actual en su propio umbral.
    window_bars = lookback_weeks * n_friday_bars
    rolling_quantile = d_friday_close.shift(1).rolling(
        window_bars, min_periods=max(20, window_bars // 4)
    ).quantile(quartile)

    # Punto medio del rango del viernes (high-low de las ultimas n_friday_bars
    # barras), tambien congelado al cierre del viernes y propagado.
    roll_max_high = df["high"].rolling(n_friday_bars, min_periods=n_friday_bars).max()
    friday_mid = ((roll_max_high + roll_min_low) / 2.0).where(is_friday).ffill()
    friday_close_price = df["close"].where(is_friday).ffill()

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["d"] = d
    out["is_first_bar_after_friday"] = is_first_bar_after_friday
    out["d_friday_close"] = d_friday_close
    out["rolling_quantile_threshold"] = rolling_quantile
    out["friday_mid"] = friday_mid
    out["friday_close_price"] = friday_close_price
    return out


def generate_signals(df, n_friday_bars, atr_period, lookback_weeks, quartile, hold_bars):
    ind = indicators(df, n_friday_bars, atr_period, lookback_weeks, quartile, hold_bars)
    idx = df.index
    n = len(idx)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    is_entry_bar = (
        ind["is_first_bar_after_friday"]
        & (ind["d_friday_close"] <= ind["rolling_quantile_threshold"])
        & ind["d_friday_close"].notna()
        & ind["rolling_quantile_threshold"].notna()
    )
    entries = is_entry_bar.copy()

    entry_positions = np.flatnonzero(is_entry_bar.to_numpy())
    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    mid_arr = ind["friday_mid"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    k2 = 1.5  # multiplicador fijo de stop en unidades de ATR (no es parametro libre)

    for start in entry_positions:
        entry_price = close_arr[start]
        entry_atr = atr_arr[start]
        target_mid = mid_arr[start]
        if not np.isfinite(entry_atr) or not np.isfinite(target_mid):
            continue
        stop_price = entry_price - k2 * entry_atr
        max_bar = min(start + hold_bars, n - 1)
        exit_idx = max_bar  # por defecto: tope de permanencia
        for j in range(start + 1, max_bar + 1):
            if high_arr[j] >= target_mid:
                exit_idx = j
                break
            if close_arr[j] <= stop_price:
                exit_idx = j
                break
        exits_arr[exit_idx] = True

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits