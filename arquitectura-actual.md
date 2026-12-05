# Diagnóstico arquitectónico — Sesión 09 (pre-work)

Estado del servicio IA `software-estimator` al cierre de Sesión 08 (persistencia pgvector +
búsqueda semántica), comportamiento observado al pasarle una transcripción cruda, fallos
concretos y propuesta de evolución hasta cerrar el bucle **transcripción → estimación**.

> Observaciones en español; comandos, payloads y nombres de campo en inglés.
> Trace reproducible con `examples/trace_s09.py` (cliente únicamente; no añade lógica al
> servicio). Ejecutado el 2026-12-05 contra `http://localhost:8080` con corpus
> `data/budgets_sample.json` ya ingerido.

> **Nota de nombres.** El enunciado habla de `ingest/`, `embedding_pipeline/`, `storage/`.
> En este repo (tras el refactor de capas) eso corresponde a `app/generation/rag/` +
> `app/foundation/persistence/` y los endpoints `POST /embeddings/ingest` y `POST /search`.
> No hay módulo `ingestion/` operativo (solo paquete reservado).

---

## 1. Diagrama de la arquitectura actual (cierre S08)

Tres capas. El servicio IA está bajado un nivel. El **borde sombreado / nodo final** marca
dónde acaba lo implementado hoy: el flujo muere en *lista de chunks + distancias*. **No
existe ninguna flecha que vaya desde una transcripción hasta una estimación fundamentada
en el corpus.**

```mermaid
flowchart TB
    subgraph FE["① Frontend"]
        UI["Streamlit chat / Swagger Try-it-out"]
    end

    subgraph BIZ["② Backend de negocio (opcional)"]
        Client["HTTP client<br/>(curl / scripts / futuro Rails)"]
    end

    subgraph AI["③ Servicio IA — software-estimator (FastAPI)"]
        direction TB

        subgraph API["app/api — transporte"]
            EpEstimate["POST /api/v1/estimate<br/>(LLM libre, sin RAG)"]
            EpSessions["POST /api/v1/sessions/.../estimate"]
            EpIngest["POST /embeddings/ingest"]
            EpSearch["POST /search"]
        end

        subgraph FOUND["app/foundation"]
            LLM["llm/ LiteLLM"]
            Persist[("persistence/<br/>Postgres + pgvector<br/>documents + chunks<br/>cosine · sin índice HNSW")]
            Prompts["prompts/ Jinja"]
        end

        subgraph GEN["app/generation"]
            CAG["cag/ EstimationService<br/>+ caches"]
            Conv["conversation/ sessions"]
            RAG["rag/<br/>chunker · embedder · service"]
        end
    end

    UI --> Client
    Client --> EpSearch
    Client --> EpEstimate

    EpIngest --> RAG
    RAG -->|"chunk → embed → INSERT"| Persist

    EpSearch --> RAG
    RAG -->|"embed_one(query)"| RAG
    RAG -->|"k-NN cosine"| Persist
    Persist -->|"top-k + distance"| EpSearch

    EpEstimate --> CAG --> LLM
    EpSessions --> Conv
    EpSessions --> CAG

    EpSearch -. "⛔ FIN: chunks, no estimación RAG" .-> END(["❓ estimación fundamentada?<br/>NO EXISTE"])

    classDef done fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px;
    classDef edge fill:#fff8e1,stroke:#f9a825,stroke-width:3px,stroke-dasharray:4 3;
    classDef missing fill:#ffebee,stroke:#c62828,stroke-width:2px,stroke-dasharray:6 4,color:#b71c1c;

    class EpIngest,RAG,Persist,EpEstimate,CAG,LLM,Conv,Prompts done;
    class EpSearch edge;
    class END missing;
```

Flujo corto si llega una transcripción hoy: o bien se manda a `/estimate` (LLM sin
corpus) o a `/search` (chunks sin generación). No hay puente entre ambos.

---

## 2. Trace anotado de `02_ambiguous.txt`

Precondiciones: Postgres + API en `localhost:8080`, corpus sample ingerido,
`OPENAI_API_KEY` con crédito.

```bash
# from repo root
docker compose up -d postgres api
# (si hace falta) uv run alembic upgrade head
# (si hace falta) uv run python scripts/ingest_budgets_sample.py --base-url http://localhost:8080

uv run python examples/trace_s09.py examples/transcripts/02_ambiguous.txt
```

Comando equivalente manual para el paso 2:

```bash
# Full transcript → expected 422 (max_length=2000)
curl -s -X POST http://localhost:8080/search \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"$(python -c "print(open('examples/transcripts/02_ambiguous.txt',encoding='utf-8').read())")\", \"k\": 5}"

# Truncated to 2000 chars → 200 + top-5
python -c "print(open('examples/transcripts/02_ambiguous.txt',encoding='utf-8').read()[:2000])" > /tmp/q.txt
# then POST {"query": <contents of /tmp/q.txt>, "k": 5}
```

### Paso 1 — Embeber la transcripción completa

No hay endpoint HTTP que devuelva el vector crudo (el embed ocurre *dentro* de
`/search` e ingest). El script cliente llama al mismo modelo que el servicio:
`text-embedding-3-small`.

**Salida real (2026-12-05):**

```text
STEP 1 — embedding of the full transcript
transcript      : examples\transcripts\02_ambiguous.txt
chars           : 2854
model           : text-embedding-3-small
dimensionality  : 1536
L2 norm         : 1.000350
first component : 0.006248
last component  : 0.019028
```

**Comentario.** El vector es un punto 1536-d (norma ≈ 1, típico de embeddings OpenAI
normalizados) que resume *toda* la reunión a la vez: saludo, divagación, e-commerce,
fidelización, dashboard, pagos, email… Mezcla señal útil con ruido conversacional.
No es una “query de recuperación”; es un blob semántico de reunión.

### Paso 2 — Búsqueda semántica (top-5)

#### 2a) Transcripción completa → **HTTP 422** (respuesta real)

```json
{
  "detail": [
    {
      "type": "string_too_long",
      "loc": ["body", "query"],
      "msg": "String should have at most 2000 characters",
      "ctx": { "max_length": 2000 }
    }
  ]
}
```

**Comentario.** Con 2854 caracteres el contrato de `SearchRequest.query`
(`max_length=2000`) **rechaza** la transcripción antes de embeber/buscar. El sistema
actual no puede consumir el artefacto crudo del ejercicio sin truncar o reformular.

#### 2b) Truncada a 2000 chars → **HTTP 200** (respuesta real, top-5)

```json
{
  "query": "<first 2000 chars of 02_ambiguous.txt>",
  "k": 5,
  "search_time_ms": 252.71,
  "results": [
    {
      "chunk_id": 4,
      "document_id": 2,
      "chunk_type": "budget_component",
      "content": "[Project: Headless commerce checkout with Stripe and inventory sync]\n[Client sector: e-commerce | Year: 2024 | Main tech: nodejs]\n\nComponent: Checkout orchestration service\nDescription: Cart validation, tax calculation, and Stripe PaymentIntent creation with webhook reconciliation.\nTech stack: nodejs, typescript, redis\nComplexity: high\nEstimated hours: 140",
      "distance": 0.6430463075425371,
      "metadata": {
        "budget_id": "BUD-2024-002",
        "component_id": "CHK-001",
        "client_sector": "e-commerce",
        "main_technology": "nodejs",
        "estimated_hours": 140,
        "year": 2024
      }
    },
    {
      "chunk_id": 6,
      "distance": 0.6557825003735764,
      "metadata": { "budget_id": "BUD-2024-002", "component_id": "CAT-001", "client_sector": "e-commerce" },
      "content": "... Product catalog GraphQL API ... Estimated hours: 100"
    },
    {
      "chunk_id": 20,
      "distance": 0.6633894565549829,
      "metadata": { "budget_id": "BUD-2023-007", "component_id": "BILL-001", "client_sector": "media" },
      "content": "... Subscription billing ... Video-on-demand ... Estimated hours: 180"
    },
    {
      "chunk_id": 5,
      "distance": 0.6695826654569839,
      "metadata": { "budget_id": "BUD-2024-002", "component_id": "INV-001", "client_sector": "e-commerce" },
      "content": "... Inventory sync worker ... Estimated hours: 120"
    },
    {
      "chunk_id": 26,
      "distance": 0.6831167166740075,
      "metadata": { "budget_id": "BUD-2023-009", "component_id": "API-009", "client_sector": "e-commerce" },
      "content": "... Personalized product recommendations ... Estimated hours: 140"
    }
  ]
}
```

**Comentario.** Las distancias coseno están apretadas (≈0.64–0.68): poca separación
entre “muy relevante” y “tangencial”. El truncado corta el final de la reunión (donde
Rubén pide *cuánto cuesta*), así que la query pierde la intención de estimación.

### Paso 3 — Lectura de los chunks devueltos

| # | budget_id | sector | ¿Relevante para Casa Castaño? |
|---|---|---|---|
| 1 | BUD-2024-002 CHK-001 | e-commerce | **Sí parcial** — pagos/checkout encajan con “pagar con tarjeta / carrito”. |
| 2 | BUD-2024-002 CAT-001 | e-commerce | **Sí parcial** — catálogo de productos para vender online. |
| 3 | BUD-2023-007 BILL-001 | **media** | **Débil** — billing de suscripción VOD; arrastrado por “pago/billing”, no por gourmet/e-commerce. |
| 4 | BUD-2024-002 INV-001 | e-commerce | **Sí parcial** — stock/ERP; Rubén habla de stock en cuaderno. |
| 5 | BUD-2023-009 API-009 | e-commerce | **Poco** — recomendaciones ML; el cliente pidió fidelización/puntos y dashboard, no recommender. |

**Honestidad.** El retrieval “huele” a e-commerce (bien), pero:

- no aparece nada claro de **loyalty / club de puntos**,
- no aparece **panel/dashboard de pedidos**,
- no aparece **email transaccional**,
- se cuela un chunk de **media/VOD**,
- y de todos modos **nadie convierte estos chunks en una estimación**.

---

## 3. Diagnóstico: cinco fallos identificados

### Fallo 1 — La transcripción cruda no entra en `/search`
- **Problema observado:** `POST /search` con los 2854 chars de `02_ambiguous.txt` devuelve
  **422** `string_too_long` (`max_length=2000`). Solo tras truncar a mano obtenemos top-5.
- **Causa probable:** el contrato de búsqueda asume *queries cortas*, no actas de reunión;
  no hay etapa previa que resuma/reformule a un brief ≤ límite.
- **Propuesta de solución:** etapa de *query understanding / reformulation* que produzca un
  brief estructurado (y/o varios queries) antes del retrieve.

### Fallo 2 — Se usa una reunión como si fuera una query de retrieval
- **Problema observado:** distancias top-5 comprimidas entre ~0.643 y ~0.683; el ranking
  mezcla checkout útil con billing de media y recommendations poco pedidas.
- **Causa probable:** embeber el monólogo completo diluye la señal (pagos, panel, loyalty)
  en ruido social (“cuaderno”, “sobrina”, “primo en Francia”).
- **Propuesta de solución:** reformular a una o varias queries atómicas (“e-commerce checkout”,
  “admin analytics dashboard”, “loyalty points”) y fusionar resultados (o multi-query retrieve).

### Fallo 3 — Desajuste de idioma/registro query ↔ corpus
- **Problema observado:** la query está en **español coloquial**; los chunks del corpus están
  en **inglés técnico** con headers `[Project]…`. Aun así recupera e-commerce, pero también
  falsos amigos semánticos (subscription billing en media).
- **Causa probable:** no hay normalización de idioma ni glosario dominio; el embedder alinea
  conceptos aproximados sin filtro de sector/intención.
- **Propuesta de solución:** reformular el brief a inglés alineado al corpus *y/o* filtrar por
  `client_sector` / metadata antes del k-NN.

### Fallo 4 — Retrieval sin filtro de metadata ni umbral de relevancia
- **Problema observado:** entra `BUD-2023-007` (sector **media**) entre resultados
  e-commerce; no hay `distance_threshold` ni filtro SQL por sector.
- **Causa probable:** `POST /search` hace k-NN puro sobre todos los chunks (seq scan), sin
  política de “soft-fail / low_confidence”.
- **Propuesta de solución:** retrieval con filtros (`client_sector`, año, tipo) + umbral de
  distancia; marcar `low_confidence` cuando todo el top-k sea mediocre.

### Fallo 5 — No existe generación RAG: el bucle no produce estimación
- **Problema observado:** tras `/search` el sistema devuelve chunks; `/estimate` sigue siendo
  un LLM sin esos chunks. No hay ensamblado de contexto ni cita de fuentes históricas.
- **Causa probable:** S08 cerró *vector store + search*; deliberadamente dejó fuera
  augmentation/generation.
- **Propuesta de solución:** orquestador RAG
  `brief → retrieve → assemble context → generate estimate (con citas)` reutilizando el
  LLM wrapper existente.

### Otros
- Granularidad chunk = 1 componente: se pierden totales del presupuesto padre al sumar a ojo.
- Truncar a 2000 chars corta el cierre donde el cliente pide precio → sesga la query.
- `/estimate` y `/search` viven en silos; el producto necesita un endpoint (o flujo) que los una.

---

## 4. Propuesta de evolución arquitectónica

Mismo esquema de tres capas; cajas **NUEVAS** marcadas.

```mermaid
flowchart TB
    subgraph FE["① Frontend"]
        UI["Streamlit / API consumers"]
    end

    subgraph AI["③ Servicio IA"]
        direction TB

        subgraph API["app/api"]
            EpRagEst["🆕 POST …/estimate-rag<br/>(o stages)"]
            EpSearch["POST /search (compat)"]
            EpIngest["POST /embeddings/ingest"]
        end

        subgraph NEW["🆕 pipeline RAG end-to-end"]
            QU["QueryUnderstanding<br/>reformulate / brief / multi-query"]
            RET["Retriever+<br/>filters · threshold · top-k"]
            AUG["ContextAssembler<br/>budget rollups · citations"]
            GEN["GroundedGenerator<br/>LLM → estimation + sources"]
        end

        subgraph EXIST["ya existe"]
            RAG["generation/rag<br/>chunk · embed · store"]
            Persist[("foundation/persistence")]
            LLM["foundation/llm"]
        end
    end

    UI --> EpRagEst
    EpRagEst --> QU --> RET --> AUG --> GEN
    RET --> RAG
    RET --> Persist
    GEN --> LLM
    EpIngest --> RAG --> Persist
    EpSearch --> RET
```

**Párrafo (responsabilidades / datos / criticidad).**  
`QueryUnderstanding` transforma la transcripción cruda en un brief (y queries) corto y
alineado al corpus — es la pieza que habría evitado el 422 y la query-ruido del trace.
`Retriever+` reutiliza pgvector pero añade filtros/umbral y devuelve chunks acotados.
`ContextAssembler` junta texto + metadata + rollups de horas del presupuesto padre y arma
el bloque de contexto con ids citables. `GroundedGenerator` llama al LLM con ese contexto y
emite la estimación (texto o estructurada) anclada a fuentes. El dato fluye
`transcript → brief/queries → hits → context_block → estimate`. **Si solo pudiera construir
una pieza primero, atacaría QueryUnderstanding/reformulation:** sin ella el resto del
pipeline sigue recibiendo actas que el API rechaza o embebe mal; el trace lo demostró con el
422 y con distancias aplastadas tras el truncado ingenuo.

---

## Cómo reproducir este entregable

```bash
uv run python examples/trace_s09.py examples/transcripts/02_ambiguous.txt
```

Salida completa del run del 2026-12-05 guardada conceptualmente en la sección 2
(valores de STEP 1 y top-5 truncado pegados tal cual).
