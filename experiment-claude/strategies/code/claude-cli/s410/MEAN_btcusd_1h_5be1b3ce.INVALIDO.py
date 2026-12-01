import numpy as np
import pandas as pd
import math

# Parámetros fijos (no libres): mantenemos el espacio de búsqueda en 5
# parámetros según lo permitido por el contrato. Los valores elegidos están
# dentro del rango sugerido por la idea para cada uno de ellos.
VENT_VOL = 375          # ventana (barras) para estimar la volatilidad de régimen, sugerido [250,500]
STOP_K_FIJO = 2.5       # multiplicador de stop de régimen, sugerido [2.0,3.0]
HORA_CORTE_VIERNES = 20 # hora UTC desde la que se considera "tarde de viernes"

PARAM_SPACE = {
    "drop_bars": (3, 20, "int"),
    "drop_k": (1.0, 3.5, "float"),
    "vent_tend": (5, 60, "int"),
    "recup_frac": (0.3, 0.8, "float"),
    "hold_bars": (6, 72, "int"),
}


def indicators(df, drop_bars, drop_k, vent_tend, recup_frac, hold_bars):
    close = df["close"]

    # (1) Extensión bajista normalizada por la volatilidad del propio régimen.
    ret_n = close / close.shift(drop_bars) - 1.0
    min_per = max(30, drop_bars * 5)
    vol_std = ret_n.rolling(window=VENT_VOL, min_periods=min_per).std()
    vol_std_safe = vol_std.replace(0.0, np.nan)
    ext_norm = ret_n / vol_std_safe

    # (2) Régimen de liquidez fina: fin de semana (sábado/domingo) + tarde del
    # viernes, usando solo el reloj de la barra actual (sin mirar al futuro).
    dow = df.index.dayofweek
    hour = df.index.hour
    es_weekend = (dow == 5) | (dow == 6)
    es_viernes_tarde = (dow == 4) & (hour >= HORA_CORTE_VIERNES)
    fin_liquidity = pd.Series(
        (es_weekend | es_viernes_tarde).astype(float), index=df.index
    )

    # (3) Contexto no roto: se usa únicamente el cierre del último día
    # COMPLETO (shift(1) sobre el resample diario) y la media de los
    # `vent_tend` cierres diarios completos anteriores a ese. Nada de esto
    # usa información del día en curso.
    daily_close = close.resample("D").last()
    daily_close_prevday = daily_close.shift(1)
    rolling_mean_daily = daily_close_prevday.rolling(window=vent_tend).mean()

    day_norm = df.index.normalize()
    ref_val = daily_close_prevday.reindex(day_norm)
    ref_val.index = df.index
    mean_val = rolling_mean_daily.reindex(day_norm)
    mean_val.index = df.index

    trend_ok = (ref_val > mean_val).astype(float)
    trend_ok = trend_ok.where(~(ref_val.isna() | mean_val.isna()), other=np.nan)
    trend_ok = trend_ok.fillna(0.0)

    # Columna auxiliar solo para inspección: umbral de disparo en unidades
    # normalizadas (depende de drop_k, aunque no es en sí una señal).
    ext_threshold = pd.Series(-float(drop_k), index=df.index)

    out = pd.DataFrame(
        {
            "ext_norm": ext_norm,
            "ext_threshold": ext_threshold,
            "vol_std": vol_std,
            "fin_liquidity": fin_liquidity,
            "trend_ok": trend_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_bars, drop_k, vent_tend, recup_frac, hold_bars):
    ind = indicators(df, drop_bars, drop_k, vent_tend, recup_frac, hold_bars)

    close = df["close"].values
    open_ = df["open"].values
    n = len(df)

    ext_norm = ind["ext_norm"].values
    vol_std = ind["vol_std"].values
    fin_liquidity = ind["fin_liquidity"].values
    trend_ok = ind["trend_ok"].values

    # Señal "cruda" calculada con el cierre de cada barra (sin mirar al
    # futuro): extensión bajista suficiente, régimen de fin de semana,
    # y contexto de tendencia no roto.
    raw_signal = np.zeros(n, dtype=bool)
    for i in range(n):
        e = ext_norm[i]
        v = vol_std[i]
        if np.isnan(e) or np.isnan(v) or v <= 0:
            continue
        if e <= -drop_k and fin_liquidity[i] >= 0.5 and trend_ok[i] >= 0.5:
            raw_signal[i] = True

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    displacement = np.nan
    entry_vol = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovery_target = entry_price + recup_frac * displacement
            stop_price = entry_price - STOP_K_FIJO * entry_vol * entry_price

            exit_now = False
            if close[i] >= recovery_target:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif close[i] <= stop_price:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
        else:
            # Entrada en la apertura de la barra siguiente a la señal.
            if i > 0 and raw_signal[i - 1]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = open_[i] if not np.isnan(open_[i]) else close[i]

                sig_idx = i - 1
                ref_idx = sig_idx - drop_bars
                if ref_idx >= 0:
                    ref_close = close[ref_idx]
                else:
                    ref_close = close[sig_idx]

                disp = ref_close - close[sig_idx]
                if disp <= 0:
                    disp = abs(close[sig_idx]) * 0.01
                displacement = disp

                ev = vol_std[sig_idx]
                entry_vol = ev if (not np.isnan(ev) and ev > 0) else 0.01

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s