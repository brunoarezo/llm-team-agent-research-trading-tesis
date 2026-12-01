import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_weak": (0.2, 2.0, "float"),
    "n_vol": (4, 20, "int"),
    "hold_bars": (1, 12, "int"),
    "tp_atr": (0.3, 3.0, "float"),
}


def indicators(df, k_weak, n_vol, hold_bars, tp_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    # --- retorno acumulado del viernes hasta la barra actual ---
    # 'first' del día siempre corresponde a la barra más temprana del propio
    # día, disponible en o antes de la barra actual: no hay fuga de futuro.
    day = idx.floor("D")
    day_open = pd.Series(open_.values, index=idx).groupby(day).transform("first")
    friday_cum_return = close / day_open - 1.0

    # --- volatilidad diaria de las últimas n_vol semanas ---
    # Se resamplea a cierres diarios, se calcula el retorno diario y su
    # desviación típica móvil, y se desplaza UN día completo hacia atrás
    # (shift(1), no futuro) antes de reindexar con ffill, de modo que el
    # valor usado en cualquier barra del día d solo dependa de días ya
    # cerrados (nunca del propio día d en curso).
    daily_close = close.resample("1D").last()
    daily_return = daily_close.pct_change()
    vol_window = max(int(round(n_vol * 5)), 3)
    min_p = max(3, vol_window // 2)
    daily_vol = daily_return.rolling(vol_window, min_periods=min_p).std()
    daily_vol_closed = daily_vol.shift(1)
    vol_daily = daily_vol_closed.reindex(idx, method="ffill")

    # --- ATR de n_vol barras (4h), causal: usa shift(1) sobre el cierre ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(n_vol, min_periods=n_vol).mean()

    out = pd.DataFrame(index=idx)
    out["day_open"] = day_open
    out["friday_cum_return"] = friday_cum_return
    out["vol_daily"] = vol_daily
    out["atr"] = atr
    return out


def generate_signals(df, k_weak, n_vol, hold_bars, tp_atr):
    ind = indicators(df, k_weak, n_vol, hold_bars, tp_atr)
    close = df["close"]
    idx = df.index
    n = len(df)

    # Última barra del viernes: se determina con aritmética pura sobre la
    # marca temporal de la propia barra (paso fijo del timeframe), sin leer
    # nunca el precio de una barra futura.
    weekday = idx.dayofweek
    next_time = idx + pd.Timedelta(hours=4)
    is_last_friday_bar = pd.Series((weekday == 4) & (next_time.dayofweek != 4), index=idx)

    friday_cum_return = ind["friday_cum_return"]
    vol_daily = ind["vol_daily"]
    atr = ind["atr"]

    weak_condition = friday_cum_return < (-k_weak * vol_daily)
    entries = is_last_friday_bar & weak_condition.fillna(False) & vol_daily.notna()
    entries = entries.fillna(False)

    # Conteo de barras desde la última entrada, propagando hacia adelante
    # (ffill = solo pasado) el índice de barra en que se entró.
    bar_pos = np.arange(n)
    entry_bar_pos = pd.Series(np.where(entries.values, bar_pos, np.nan), index=idx).ffill()
    in_trade = entry_bar_pos.notna()
    bars_since_entry = pd.Series(bar_pos - entry_bar_pos.values, index=idx)

    entry_price = pd.Series(np.where(entries.values, close.values, np.nan), index=idx).ffill()
    pos_return = (close - entry_price) / entry_price
    atr_rel = (tp_atr * atr) / entry_price

    exit_time = in_trade & (bars_since_entry == hold_bars)
    exit_tp = in_trade & (bars_since_entry >= 1) & (pos_return > atr_rel)

    exits = (exit_time | exit_tp) & (bars_since_entry >= 1)
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)