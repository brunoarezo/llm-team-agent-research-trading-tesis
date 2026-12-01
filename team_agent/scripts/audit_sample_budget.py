"""Auditoría de presupuesto de muestra: ¿cuántas operaciones da una ventana?

Fase 0.2 del plan. El número que devuelve este script decide si los gates que
dependen del tamaño de muestra (walk-forward y monkey test, gates 4 y 5 de
decisions/0006) pueden vetar automáticamente o quedan solo como métricas
registradas. Con pocas operaciones por ventana, el R² de la curva y el p-value
del monkey test no tienen poder para discriminar nada.

Metodología: se corren estrategias de referencia deliberadamente simples y sin
optimizar sobre el universo, y se cuenta cuántas operaciones caen en cada
ventana de evaluación. No interesa si son rentables — interesa el tamaño de
muestra que produce el diseño experimental.

Los costes no afectan el conteo de operaciones, así que esta auditoría no
depende de config/costs.py.

Uso:
    python -m team_agent.scripts.audit_sample_budget
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import vectorbt as vbt

from team_agent.data.market_data import load

# Ventanas de evaluación del roadmap: 12 ventanas rolling de 3 meses.
WINDOW_STARTS = pd.date_range("2022-01-01", periods=12, freq="QS")
WINDOW_MONTHS = 3

# Muestra representativa de cada clase de activo.
ASSETS = ["eurusd", "gbpjpy", "sp500", "ndx", "xauusd", "xbrusd"]
TIMEFRAMES = ["15min", "1h", "4h"]


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def sig_sma_cross(df):
    fast, slow = df.close.rolling(20).mean(), df.close.rolling(50).mean()
    long = fast > slow
    return long & ~long.shift(1, fill_value=False), ~long & long.shift(1, fill_value=False)


def sig_rsi_reversion(df):
    r = rsi(df.close)
    return r < 30, r > 70


def sig_donchian_breakout(df):
    hi = df.high.rolling(20).max().shift(1)
    lo = df.low.rolling(20).min().shift(1)
    return df.close > hi, df.close < lo


def sig_bollinger_reversion(df):
    ma = df.close.rolling(20).mean()
    sd = df.close.rolling(20).std()
    return df.close < ma - 2 * sd, df.close > ma


STRATEGIES = {
    "sma_cross": sig_sma_cross,
    "rsi_reversion": sig_rsi_reversion,
    "donchian_breakout": sig_donchian_breakout,
    "bollinger_reversion": sig_bollinger_reversion,
}


def trades_per_window(df: pd.DataFrame, entries: pd.Series, exits: pd.Series) -> list[int]:
    """Operaciones abiertas dentro de cada ventana de evaluación."""
    pf = vbt.Portfolio.from_signals(df.close, entries, exits, freq=pd.infer_freq(df.index))
    records = pf.trades.records_readable
    if records.empty:
        return [0] * len(WINDOW_STARTS)
    opened = pd.to_datetime(records["Entry Timestamp"])
    counts = []
    for start in WINDOW_STARTS:
        end = start + pd.DateOffset(months=WINDOW_MONTHS)
        counts.append(int(((opened >= start) & (opened < end)).sum()))
    return counts


def main() -> None:
    eval_start = WINDOW_STARTS[0]
    eval_end = WINDOW_STARTS[-1] + pd.DateOffset(months=WINDOW_MONTHS)

    rows = []
    for asset in ASSETS:
        for tf in TIMEFRAMES:
            df = load(asset, tf, start=str(eval_start.date()), end=str(eval_end.date()))
            if len(df) < 100:
                continue
            for name, fn in STRATEGIES.items():
                entries, exits = fn(df)
                counts = trades_per_window(df, entries.fillna(False), exits.fillna(False))
                rows.append(
                    {
                        "asset": asset,
                        "timeframe": tf,
                        "strategy": name,
                        "median_trades": int(np.median(counts)),
                        "min_trades": int(np.min(counts)),
                        "max_trades": int(np.max(counts)),
                    }
                )
            print(f"  {asset:<8} {tf:<6} listo ({len(df):,} barras)")

    report = pd.DataFrame(rows)
    report.to_csv("data/_auditoria_muestra.csv", index=False)

    print("\n=== MEDIANA DE OPERACIONES POR VENTANA DE 3 MESES ===")
    print(report.pivot_table(
        index=["asset", "timeframe"], columns="strategy", values="median_trades"
    ).to_string(float_format=lambda x: f"{x:6.0f}"))

    print("\n=== RESUMEN POR TIMEFRAME (mediana sobre activos y estrategias) ===")
    print(report.groupby("timeframe")["median_trades"].median().to_string())
    print(f"\nDetalle: data/_auditoria_muestra.csv")


if __name__ == "__main__":
    main()
