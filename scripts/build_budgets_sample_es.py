#!/usr/bin/env python3
"""Generate a Spanish corpus from ``data/budgets_sample.json`` (same IDs)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "data" / "budgets_sample.json"
_DST = _ROOT / "data" / "budgets_sample_es.json"

SUMMARIES: dict[str, str] = {
    "BUD-2024-001": (
        "API de banca móvil con autenticación OAuth 2.0 y cumplimiento PSD2"
    ),
    "BUD-2024-002": (
        "Checkout de comercio headless con Stripe y sincronización de inventario"
    ),
    "BUD-2023-003": (
        "Portal de reserva de citas de pacientes con integración HL7 FHIR"
    ),
    "BUD-2024-004": (
        "Cuadro de mando OT para KPIs de línea de fábrica y alertas de anomalías"
    ),
    "BUD-2022-005": (
        "MVP de plataforma de aprendizaje con lecciones en vídeo y cuestionarios"
    ),
    "BUD-2024-006": (
        "API de enrutado de última milla con app móvil para conductores"
    ),
    "BUD-2023-007": (
        "Catálogo de vídeo bajo demanda y facturación de suscripciones"
    ),
    "BUD-2024-008": (
        "Libro mayor de pagos a comercios con exportaciones de conciliación"
    ),
    "BUD-2023-009": (
        "Recomendaciones personalizadas de productos para una tienda online"
    ),
    "BUD-2024-010": (
        "Recordatorios de adherencia a medicación para pacientes crónicos"
    ),
    "BUD-2022-011": (
        "Puntuación de mantenimiento predictivo para máquinas CNC"
    ),
    "BUD-2024-012": "Control de acceso al campus con credenciales QR",
    "BUD-2023-013": (
        "Optimizador de ubicación en almacén para pedidos de salida"
    ),
    "BUD-2024-014": (
        "CMS editorial con vistas previas SEO y publicación programada"
    ),
    "BUD-2024-015": (
        "Asistente interno de triaje de tickets con alertas en Slack"
    ),
}

COMPONENTS: dict[str, tuple[str, str]] = {
    "AUTH-001": (
        "Backend de autenticación OAuth 2.0",
        "Implementación de flujos OAuth 2.0 (código de autorización, refresh "
        "token) con gestión de sesión JWT, aislamiento multi-inquilino de "
        "tokens y limitación de tasa por cliente.",
    ),
    "API-001": (
        "API REST de cuentas y pagos",
        "Endpoints REST para saldos, transferencias y exportación de extractos "
        "con claves de idempotencia y registro de auditoría.",
    ),
    "COMP-001": (
        "Controles de cumplimiento PSD2",
        "Ganchos de autenticación reforzada del cliente y registro de "
        "consentimientos alineados con los requisitos PSD2.",
    ),
    "CHK-001": (
        "Servicio de orquestación de checkout",
        "Validación del carrito, cálculo de impuestos y creación de "
        "PaymentIntent de Stripe con conciliación por webhooks.",
    ),
    "INV-001": (
        "Worker de sincronización de inventario",
        "Actualizaciones de stock nocturnas y casi en tiempo real desde "
        "webhooks ERP hacia el catálogo de productos.",
    ),
    "CAT-001": (
        "API GraphQL de catálogo de productos",
        "Esquema GraphQL optimizado para lectura de SKUs, variantes y tramos "
        "de precio.",
    ),
    "FHIR-001": (
        "Adaptador FHIR de pacientes",
        "Adaptador bidireccional HL7 FHIR R4 para recursos Patient y "
        "Appointment frente al HIS hospitalario.",
    ),
    "BOOK-001": (
        "UI de reserva de citas",
        "Calendario de reservas responsive con retención de huecos, "
        "recordatorios y políticas de cancelación.",
    ),
    "NOTIF-001": (
        "Recordatorios SMS y correo",
        "Recordatorios de cita plantillados vía pasarela SMS y correo "
        "transaccional.",
    ),
    "INGEST-001": (
        "Ingesta de telemetría OPC-UA",
        "Ingesta de telemetría industrial OPC-UA desde controladores de línea "
        "hacia un bus de eventos.",
    ),
    "DASH-001": (
        "Cuadro de mando de KPIs de línea",
        "Visualización en tiempo casi real de OEE, throughput y tiempos de "
        "parada por línea de producción.",
    ),
    "ALERT-001": (
        "Motor de alertas de anomalías",
        "Detección de anomalías sobre series temporales de sensores y "
        "despacho de alertas a mantenimiento.",
    ),
    "LMS-001": (
        "API de cursos e inscripción",
        "Gestión de cursos, matrículas y progreso del alumnado con roles de "
        "profesor y alumno.",
    ),
    "VID-001": (
        "Integración de streaming de vídeo",
        "Integración con proveedor de streaming para lecciones en vídeo, "
        "subtítulos y control de acceso.",
    ),
    "QUIZ-001": (
        "Motor de cuestionarios",
        "Cuestionarios autoevaluables con puntuación, reintentos y feedback "
        "inmediato.",
    ),
    "ROUTE-001": (
        "Servicio de optimización de rutas",
        "Optimización de rutas de última milla con ventanas horarias y "
        "capacidad de vehículos.",
    ),
    "DRV-001": (
        "App móvil del conductor",
        "Aplicación móvil para conductores con navegación, prueba de entrega "
        "y estado de paradas.",
    ),
    "TRACK-001": (
        "Mapa de seguimiento en vivo",
        "Mapa en tiempo real de la flota para el centro de operaciones y el "
        "cliente final.",
    ),
    "CAT-007": (
        "Servicio de catálogo de contenidos",
        "Catálogo de títulos VOD con metadatos, disponibilidad regional y "
        "listas de reproducción.",
    ),
    "BILL-001": (
        "Facturación de suscripciones",
        "Ciclos de facturación, prorrateo y cobros recurrentes para planes de "
        "suscripción.",
    ),
    "PLAY-001": (
        "API de derechos de reproducción",
        "Comprobación de entitlements antes del playback y emisión de tokens "
        "de licencia temporales.",
    ),
    "LED-001": (
        "Libro mayor de doble entrada",
        "Motor de contabilidad de doble entrada para asientos de liquidación "
        "y pagos a comercios.",
    ),
    "PAYOUT-001": (
        "Ejecutor de lotes de pagos",
        "Generación y envío de lotes de pagos a comercios con reintentos y "
        "estado de liquidación.",
    ),
    "REC-001": (
        "Exportación CSV de conciliación",
        "Exportaciones CSV de conciliación bancaria y de procesador de pagos "
        "para finanzas.",
    ),
    "REC-009": (
        "Jobs por lotes de recomendaciones",
        "Entrenamiento y materialización por lotes de recomendaciones de "
        "productos por usuario.",
    ),
    "API-009": (
        "API de recomendaciones",
        "Endpoints de recomendaciones en tiempo de consulta con filtrado por "
        "catálogo activo.",
    ),
    "PLAN-001": (
        "Servicio de plan de medicación",
        "Planes de medicación, dosis y horarios para pacientes crónicos con "
        "historial clínico.",
    ),
    "PUSH-001": (
        "Despachador de recordatorios push",
        "Envío de recordatorios push y SMS para adherencia al tratamiento "
        "prescrito.",
    ),
    "FEAT-001": (
        "Pipeline de características de sensores",
        "Extracción de características a partir de vibración y temperatura de "
        "máquinas CNC.",
    ),
    "MODEL-001": (
        "Servicio de modelo de riesgo de fallo",
        "Puntuación de riesgo de fallo y ventanas de mantenimiento predictivo "
        "para CNC.",
    ),
    "BADGE-001": (
        "Emisor de credenciales QR",
        "Emisión y rotación de credenciales QR para acceso a edificios del "
        "campus.",
    ),
    "GATE-001": (
        "API de validación en tornos",
        "Validación en tornos/puertas con registro de accesos y revocación "
        "inmediata.",
    ),
    "SLOT-001": (
        "Optimizador de ubicación",
        "Optimización de slotting de picking para pedidos de salida en "
        "almacén.",
    ),
    "WMS-001": (
        "Adaptador de integración WMS",
        "Adaptador hacia el WMS para ubicaciones, oleadas de picking y "
        "confirmaciones.",
    ),
    "CMS-001": (
        "API CMS de artículos",
        "API de CMS editorial para borradores, revisión y publicación de "
        "artículos.",
    ),
    "SEO-001": (
        "Servicio de vista previa SEO",
        "Generación de vistas previas SEO (title, description, OG) antes de "
        "publicar.",
    ),
    "SCHED-001": (
        "Worker de publicación programada",
        "Publicación diferida de contenidos según calendario editorial.",
    ),
    "TRIAGE-001": (
        "Clasificador de triaje de tickets",
        "Clasificación automática de tickets internos por urgencia y equipo "
        "asignado.",
    ),
    "SLACK-001": (
        "Puente de alertas Slack",
        "Envío de alertas de triaje a canales Slack con enlaces al ticket.",
    ),
}


def main() -> int:
    """Write ``data/budgets_sample_es.json`` with Spanish text fields.

    :return: Process exit code.
    :raises: Does not raise under normal operation.
    """
    budgets = json.loads(_SRC.read_text(encoding="utf-8"))
    out: list[dict] = []
    missing: list[str] = []
    for budget in budgets:
        translated = copy.deepcopy(budget)
        budget_id = translated["budget_id"]
        if budget_id not in SUMMARIES:
            missing.append(f"summary:{budget_id}")
        else:
            translated["project_summary"] = SUMMARIES[budget_id]
        for component in translated["components"]:
            component_id = component["component_id"]
            if component_id not in COMPONENTS:
                missing.append(f"component:{component_id}")
                continue
            name, description = COMPONENTS[component_id]
            component["name"] = name
            component["description"] = description
        out.append(translated)
    if missing:
        print(f"Missing translations: {missing}", file=sys.stderr)
        return 1
    _DST.write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {_DST} ({len(out)} budgets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
