"""Lo que se mide de una sesión de la mesa (decisions/0152, 0158).

Tres fuentes y una regla: lo que el servidor vio (`ContextoMesa`) manda sobre
lo que el Líder declaró (`InformeMesa`); el transcript da lo que ninguno de
los dos sabe (subagentes y sus tokens, que el `usage` del CLI puede no
incluir). Nada de aquí vuelve al modelo.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from mesa.informe import reglas_candidatas_de

_TOKENS = re.compile(r"subagent_tokens:\s*(\d+)")


@dataclass
class MetricasMesa:
    n_turnos: int = 0
    n_subagentes: dict[str, int] = field(default_factory=dict)
    tokens_subagentes: int = 0
    n_memoria: int = 0
    n_fichas: int = 0                 # fichas pedidas (sueltas o en lote)
    n_fichas_distintas: int = 0       # pares (symbol, timeframe) distintos
    n_fichas_en_cache: int = 0        # pedidas que se sirvieron sin recalcular
    n_forense: int = 0
    n_iteraciones_recomendadas: int = 0
    n_iteraciones_enviadas: int = 0
    aprobadas_de_iteracion: int = 0
    n_reglas_candidatas: int = 0
    celdas_atacadas: dict[str, int] = field(default_factory=dict)
    reparto: dict[str, int] = field(default_factory=dict)
    n_celda_saturada: int = 0
    n_idea_invalida: int = 0
    descartadas_por_eje: dict[str, int] = field(default_factory=dict)
    descartadas_por_quien: dict[str, int] = field(default_factory=dict)


def _eventos(transcript):
    ruta = Path(transcript)
    if not ruta.exists():
        return
    for linea in ruta.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(linea)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict):
            yield ev


def contar_subagentes(transcript) -> tuple[dict[str, int], int]:
    """Subagentes lanzados por tipo y la suma de sus `subagent_tokens`.

    Cada `tool_use` de nombre Agent lleva `input.subagent_type`; su
    `tool_result` termina con `<usage>subagent_tokens: N ...</usage>`. Un
    `tool_result` que no responde a un Agent no cuenta."""
    tipos: dict[str, str] = {}
    conteo: Counter = Counter()
    tokens = 0
    for ev in _eventos(transcript):
        contenido = (ev.get("message") or {}).get("content")
        if not isinstance(contenido, list):
            continue
        for b in contenido:
            if not isinstance(b, dict):
                continue
            if (ev.get("type") == "assistant" and b.get("type") == "tool_use"
                    and b.get("name") in ("Agent", "Task")):
                tipo = str((b.get("input") or {}).get("subagent_type") or "?")
                tipos[b.get("id")] = tipo
                conteo[tipo] += 1
            elif (ev.get("type") == "user" and b.get("type") == "tool_result"
                  and b.get("tool_use_id") in tipos):
                m = _TOKENS.search(json.dumps(b.get("content"), ensure_ascii=False))
                if m:
                    tokens += int(m.group(1))
    return dict(conteo), tokens


def turnos_del_lider(transcript) -> int:
    """`num_turns` del último evento `result` (vale el último, ver mesa/driver.py)."""
    turnos = 0
    for ev in _eventos(transcript):
        if ev.get("type") == "result":
            turnos = int(ev.get("num_turns") or 0)
    return turnos


def medir(ctx, informe, transcript) -> MetricasMesa:
    """Las métricas de la sesión. Las iteraciones y el reparto salen del
    contexto (verdad del servidor); del informe, solo lo que únicamente el
    Líder sabe: recomendaciones del forense, reglas candidatas y descartes."""
    por_tipo, tokens = contar_subagentes(transcript)
    outcomes = ctx.outcomes_numerados          # toma el candado: fuera del `with`
    with ctx.lock:
        registro = list(ctx.registro)
        celdas = dict(ctx.celdas_enviadas)
        iteraciones = dict(ctx.iteraciones)
        n_fichas, distintas, en_cache = ctx.n_fichas, len(ctx.fichas), ctx.n_fichas_en_cache
        n_saturada, n_invalida = ctx.n_celda_saturada, ctx.n_idea_invalida
    envios = informe.envios if informe else []
    descartadas = informe.descartadas_antes_del_laboratorio if informe else []
    return MetricasMesa(
        n_turnos=turnos_del_lider(transcript),
        n_subagentes=por_tipo,
        tokens_subagentes=tokens,
        n_memoria=sum(1 for r in registro if r.get("herramienta") == "consultar_memoria"),
        n_fichas=n_fichas,
        n_fichas_distintas=distintas,
        n_fichas_en_cache=en_cache,
        n_forense=por_tipo.get("forense", 0),
        n_iteraciones_recomendadas=sum(1 for e in envios
                                       if e.forense and e.forense.recomendacion == "iterar"),
        n_iteraciones_enviadas=len(iteraciones),
        aprobadas_de_iteracion=sum(1 for n in iteraciones
                                   if n in outcomes and outcomes[n].approved),
        n_reglas_candidatas=len(reglas_candidatas_de(informe) or []),
        celdas_atacadas=dict(Counter(" ".join(clave) for clave, _ in celdas.values())),
        reparto=dict(Counter(cat for _, cat in celdas.values())),
        n_celda_saturada=n_saturada,
        n_idea_invalida=n_invalida,
        descartadas_por_eje=dict(Counter(d.eje for d in descartadas)),
        descartadas_por_quien=dict(Counter(d.descartada_por for d in descartadas)),
    )
