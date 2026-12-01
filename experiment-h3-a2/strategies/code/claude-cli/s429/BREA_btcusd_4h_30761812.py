import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_low": (10, 100, "int"),
    "reclaim_bars": (1, 8, "int"),
    "hold_bars": (4, 40, "int"),
    "atr_mult": (0.5, 3.5, "float"),
}


def indicators(df, lookback_low, reclaim_bars, hold_bars, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Minimo de referencia: el minimo mas bajo de las lookback_low barras
    # PREVIAS a cada barra (sin incluir la barra actual).
    ref_low = low.shift(1).rolling(window=lookback_low, min_periods=lookback_low).min()

    # ATR(14) clasico, usando solo datos pasados/actuales (ya cerrados).
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # Barra de quiebre: su low perfora el ref_low vigente en esa barra.
    breach = low < ref_low

    out = pd.DataFrame(index=df.index)
    out["ref_low"] = ref_low
    out["atr14"] = atr14
    out["breach"] = breach.astype(float)

    # Para cada barra, buscamos si en las ultimas reclaim_bars barras
    # (incluyendo la actual, pero el quiebre debe ser una barra anterior
    # o la propia, ya cerrada) hubo un breach, y guardamos el low y close
    # minimos/relevantes de esa barra de quiebre (la mas reciente con breach).
    breach_low = low.where(breach)
    breach_close = close.where(breach)
    breach_ref_low = ref_low.where(breach)

    # Ultimo valor de breach dentro de la ventana de reclaim_bars (incluye
    # la barra actual hacia atras), usando solo informacion ya disponible
    # en la barra actual (ventana retrospectiva).
    last_breach_low = breach_low.rolling(window=reclaim_bars, min_periods=1).apply(
        lambda s: s.dropna().iloc[-1] if s.dropna().shape[0] > 0 else np.nan, raw=False
    )
    last_breach_close = breach_close.rolling(window=reclaim_bars, min_periods=1).apply(
        lambda s: s.dropna().iloc[-1] if s.dropna().shape[0] > 0 else np.nan, raw=False
    )
    last_breach_ref_low = breach_ref_low.rolling(window=reclaim_bars, min_periods=1).apply(
        lambda s: s.dropna().iloc[-1] if s.dropna().shape[0] > 0 else np.nan, raw=False
    )

    out["last_breach_low"] = last_breach_low
    out["last_breach_close"] = last_breach_close
    out["last_breach_ref_low"] = last_breach_ref_low

    # Nivel de invalidacion para la salida: low de la barra de quiebre
    # menos atr_mult*ATR(14), evaluado en el momento del quiebre.
    invalidation_level = last_breach_low - atr_mult * atr14
    out["invalidation_level"] = invalidation_level

    return out


def generate_signals(df, lookback_low, reclaim_bars, hold_bars, atr_mult):
    ind = indicators(df, lookback_low, reclaim_bars, hold_bars, atr_mult)
    close = df["close"]

    has_breach = ind["last_breach_low"].notna()

    # Condiciones de entrada (reclamo del minimo barrido):
    # 1) hubo un quiebre dentro de las ultimas reclaim_bars barras
    # 2) el cierre actual recupera el minimo de referencia previo al quiebre
    # 3) el cierre actual supera el cierre de la barra del quiebre
    cond_reclaim_level = close > ind["last_breach_ref_low"]
    cond_above_breach_close = close > ind["last_breach_close"]

    raw_entry = has_breach & cond_reclaim_level & cond_above_breach_close
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    invalidation_level = np.nan

    entries_list = []
    exits_list = []

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    invalidation_vals = ind["invalidation_level"].values

    for i in range(len(df)):
        entry_signal = False
        exit_signal = False

        if not in_position:
            if raw_entry_vals[i]:
                entry_signal = True
                in_position = True
                bars_in_trade = 0
                invalidation_level = invalidation_vals[i]
        else:
            bars_in_trade += 1
            invalidation_hit = (
                not np.isnan(invalidation_level) and close_vals[i] < invalidation_level
            )
            time_hit = bars_in_trade >= hold_bars
            if invalidation_hit or time_hit:
                exit_signal = True
                in_position = False
                bars_in_trade = 0
                invalidation_level = np.nan

        entries_list.append(entry_signal)
        exits_list.append(exit_signal)

    entries = pd.Series(entries_list, index=df.index)
    exits = pd.Series(exits_list, index=df.index)

    return entries, exits