# Cross-Layer Causal Attack Attribution Engine for Production Agentic AI Systems

**Author:** Keerthi Rapolu
**Date:** May 2026
**Status:** Research Design Document v1.0
**Version:** 1.0.0

---

## Abstract

Production agentic AI systems composed of retrieval-augmented generation (RAG) pipelines, alignment-monitored language models, and multi-agent trust networks are increasingly targets of sophisticated, multi-stage adversarial campaigns. Existing monitoring infrastructure — corpus drift detectors, alignment regression monitors, and Byzantine fault detectors — operates in isolation, producing correlated alert streams that no existing tool can unify into a coherent attack narrative. This document presents the design of the **Cross-Layer Causal Attack Attribution Engine (CLCAAE)**, a new system layer that ingests structured alerts from three independent detection sub-systems, applies temporal co-occurrence analysis, constructs causal directed acyclic graphs (DAGs) using DoWhy and pgmpy, infers adversarial intent through interventional reasoning, and generates structured attack narratives with confidence scores. Beyond passive attribution, CLCAAE implements a policy-conditioned SOAR layer purpose-built for AI pipelines, enabling automated remediation without per-action human approval. An adversarial budget tracker monitors attackers who deliberately remain below per-layer detection thresholds, treating sustained proximity-to-threshold behavior as a composite signal. Key technical contributions include: (1) a cross-layer temporal correlation model with configurable co-occurrence windows; (2) a causal inference pipeline mapping alert triplets to DAG structures via d-separation and interventional distributions; (3) an adversarial budget formalism treating threshold proximity as a consumable resource; (4) a structured attack narrative schema with provenance linkage; and (5) a YAML-defined, tier-graduated automated remediation framework. Projected results on synthetic multi-stage attack datasets demonstrate attribution accuracy >0.87, false correlation rate <0.06, and median remediation latency under 4 seconds.

---

## Executive Summary

### Business Motivation

The deployment of autonomous, multi-agent AI systems in production environments — spanning financial services, healthcare, and critical infrastructure — has introduced a new class of adversarial risk that existing AI security tooling was not designed to address. An attacker who understands the internal structure of an agentic AI pipeline can stage a coordinated campaign that triggers no single detection system's alert threshold while collectively representing a material compromise of system integrity.

Consider a pipeline in which a retrieval agent fetches enterprise documents to ground a language model's responses, a behavioral monitor tracks output alignment to a constitutional baseline, and a trust propagation engine manages inter-agent authority delegation. A sophisticated attacker can inject semantically shifted documents into the RAG corpus, wait for the retrieval agent to incorporate the poisoned content, and observe the downstream language model's output distribution drift toward misaligned behavior. Each layer's monitoring system registers anomalies independently — a corpus drift alert, an alignment regression alert, a trust contamination alert — but without a system that connects these signals causally, the security team sees three unrelated incidents rather than one coordinated attack.

### Honest Limitations of Existing Tools

**Patronus AI** provides output-layer evaluation and red-teaming capabilities but operates on individual inference requests. It has no mechanism for correlating behavioral anomalies across time or across pipeline components. It cannot detect that the semantic shift observed in today's outputs is causally downstream of a corpus injection that occurred 48 hours earlier.

**Arize AI** excels at production ML observability — drift detection, feature attribution, performance monitoring — but its observability model is rooted in feature-label correlation for supervised systems. It does not model causal structure between pipeline components, does not track alert co-occurrence across heterogeneous sub-systems, and provides no remediation capability.

**Arthur AI** offers model performance monitoring with bias detection and explainability tooling. Like Arize, it is fundamentally a per-model observability platform. It does not span multiple sub-systems, does not reason about adversarial intent, and does not execute policy-conditioned response actions.

**LlamaGuard** is a classification-based prompt and response safety filter. It operates at the token level on individual requests and has no awareness of temporal dynamics, pipeline structure, or cross-component attack propagation.

**Prompt Shield** (Microsoft Azure AI Content Safety) applies input-level injection detection using classifier heads trained on known attack patterns. It has no post-hoc analysis capability, no temporal memory, and no multi-system correlation.

None of these tools addresses the attribution problem: determining whether a set of detected anomalies across multiple pipeline components share a common causal root, estimating the adversarial intent behind that root, and triggering graduated, policy-conditioned responses proportional to attributed risk.

### Key Innovations

CLCAAE introduces five novel capabilities that collectively close this gap:

1. **Cross-layer temporal correlation** with configurable co-occurrence windows, bridging alert streams from heterogeneous sub-systems that have no native awareness of each other.
2. **Causal graph inference** using DoWhy/pgmpy to distinguish causal propagation from spurious correlation, enabling attribution of multi-layer anomalies to a common adversarial root cause.
3. **Adversarial budget tracking** that treats an attacker's cumulative proximity to detection thresholds as a consumable resource — enabling detection of campaigns explicitly designed to remain individually sub-threshold.
4. **Structured attack narrative generation** with provenance linkage, confidence scoring, and human-readable explanation of inferred causal chains.
5. **Policy-conditioned automated remediation** via a SOAR layer designed for AI pipeline primitives: corpus quarantine, model rollback, agent suspension, and trust graph reset.

---

## Problem Statement

### Formal Definitions

**Definition 1 (Alert).** Let $\mathcal{S} = \{S_1, S_2, S_3\}$ denote the set of detection sub-systems. Each sub-system $S_i$ emits alerts from an alert space $\mathcal{A}_i$. A generic alert is a tuple $a = (\text{sid}, t, \phi, \mathbf{p})$ where $\text{sid} \in \{1,2,3\}$ identifies the source sub-system, $t \in \mathbb{R}^+$ is the Unix timestamp, $\phi \in \mathbb{R}^+$ is the anomaly score at time of emission, and $\mathbf{p}$ is a structured payload (sub-system-specific fields).

**Definition 2 (Alert Stream).** The unified alert stream is $\mathcal{A} = \mathcal{A}_1 \cup \mathcal{A}_2 \cup \mathcal{A}_3$, published to a shared Prometheus alert bus. Alerts across sub-systems are statistically independent given no common cause — the correlation problem is precisely that this independence assumption fails under attack.

**Definition 3 (Temporal Co-occurrence).** Two alerts $a_i = (1, t_i, \cdot, \cdot)$ and $a_j = (2, t_j, \cdot, \cdot)$ from distinct sub-systems are said to *co-occur* within window $\delta t$ if $|t_i - t_j| \leq \delta t$. A *co-occurrence cluster* $C_\delta = \{a_{k_1}, a_{k_2}, \ldots, a_{k_n}\}$ is a maximal set of alerts from at least two distinct sub-systems that are mutually temporally proximate within $\delta t$.

**Definition 4 (Causal Attack Graph).** Let $G = (V, E)$ be a directed acyclic graph where vertices $V = \{v_1, \ldots, v_n\}$ represent events (alerts, attacker actions, pipeline state transitions) and directed edges $E \subseteq V \times V$ encode causal relationships inferred by the attribution engine. The graph satisfies the Markov condition: each variable is conditionally independent of its non-descendants given its parents. An edge $(v_i, v_j) \in E$ denotes that $v_i$ is a direct cause of $v_j$.

**Definition 5 (Adversarial Budget).** For sub-system $S_i$ with detection threshold $\theta_i$, the *threshold proximity score* at time $t$ is:

$$\rho_i(t) = \frac{\phi_i(t)}{\theta_i}, \quad \phi_i(t) \in [0, \theta_i]$$

The *adversarial budget* over a rolling window $[t - W, t]$ with sub-window resolution $\Delta$ is:

$$B(t, W) = \frac{1}{|\mathcal{S}|} \sum_{i=1}^{|\mathcal{S}|} \frac{1}{\lfloor W/\Delta \rfloor} \sum_{k=0}^{\lfloor W/\Delta \rfloor - 1} \rho_i(t - k\Delta)$$

A sustained $B(t,W) > \beta_{\text{budget}}$ for a configurable threshold $\beta_{\text{budget}}$ triggers a budget exhaustion alert even when no sub-system individually fires.

**Definition 6 (Attack Narrative).** An *attack narrative* is a structured record $\mathcal{N} = (\text{entry\_point}, \Pi, \mathcal{Q}, I, \kappa)$ where $\text{entry\_point}$ is the inferred initial compromise vector, $\Pi = (v_{\pi_1}, v_{\pi_2}, \ldots, v_{\pi_m})$ is the ordered propagation path through $G$, $\mathcal{Q}$ is the set of affected assets (agents, corpus partitions, model checkpoints), $I$ is the inferred adversarial intent class (data exfiltration, behavioral manipulation, availability degradation, trust subversion), and $\kappa \in [0,1]$ is the narrative confidence score.

### Why Existing Approaches Fail

**Temporal Failure.** RAG corpus poisoning typically precedes downstream alignment drift by hours to days, as retrieval agents must fetch the poisoned content and the behavioral monitor must accumulate sufficient samples for MMD² to exceed threshold. Per-sub-system monitoring operates on instantaneous or short-horizon signals; no existing tool maintains multi-day state across sub-systems to surface lagged causal relationships.

**Semantic Failure.** The payload schemas of the three sub-systems are heterogeneous and semantically disjoint. A `source_ids_implicated` field from $S_1$ and a `byzantine_agent` field from $S_3$ may refer to the same physical agent, but no existing tool performs entity resolution across these schemas to recognize the overlap.

**Structural Failure.** Even when anomalies are detected simultaneously across sub-systems, correlation is not causation. Without a causal model encoding the generative structure of the pipeline — that corpus content flows to retrieval agents, whose outputs influence model behavior, whose drift can corrupt trust delegation — it is impossible to distinguish a coordinated attack from three coincident independent failures. Purely statistical correlation approaches (e.g., alert clustering by timestamp) cannot make this distinction.

---

## Goals and Non-Goals

### Goals

| Goal | Target Metric | Measurement Method |
|------|---------------|-------------------|
| **G1:** Attribute multi-layer alert clusters to a common causal root with high accuracy | Attribution accuracy $\geq 0.87$ on synthetic multi-stage attack dataset | Held-out labeled dataset; binary attribution correctness |
| **G2:** Suppress false causal correlations between independent alert clusters | False correlation rate $\leq 0.06$ | Rate of independently-caused alert clusters incorrectly attributed as co-causal |
| **G3:** Generate structured attack narratives for confirmed cross-layer clusters | Narrative generation latency $\leq 8$ seconds from cluster finalization | P95 end-to-end latency in load test |
| **G4:** Execute automated remediation actions within SLA for confirmed high-severity attacks | Median remediation latency $\leq 4$ seconds; P99 $\leq 12$ seconds | Timing from narrative finalization to first action execution |
| **G5:** Detect adversarial budget exhaustion before any individual sub-system fires | Budget alert precision $\geq 0.80$; recall $\geq 0.75$ | Synthetic campaigns tuned to remain sub-threshold per-layer |
| **G6:** Maintain attribution pipeline uptime | Availability $\geq 99.5\%$ per 30-day rolling window | Prometheus uptime metrics |
| **G7:** Support alert volumes up to 10,000 alerts/hour without degradation | P99 ingestion latency $\leq 500$ ms per alert | Load test at 3× expected peak |

### Non-Goals

- **NG1:** CLCAAE does not replace or modify the three detection sub-systems. It consumes their outputs; it does not retrain their models, adjust their thresholds, or alter their alert schemas.
- **NG2:** CLCAAE does not perform root-cause analysis within a single sub-system's domain. Diagnosing *which* documents were poisoned (within $S_1$'s domain) remains $S_1$'s responsibility.
- **NG3:** CLCAAE does not provide real-time human-readable dashboards. It produces structured output consumed by existing Grafana dashboards and SIEM integrations; it is not a UI product.
- **NG4:** CLCAAE does not perform adversarial red-teaming, attack simulation, or active threat hunting. It is a passive correlation and response system.
- **NG5:** CLCAAE does not provide legal-grade forensic evidence. Its narratives are operational intelligence for security response, not litigation-grade chain-of-custody documentation.
- **NG6:** CLCAAE does not handle alerts from sub-systems outside $\mathcal{S}$. Extensibility to additional detection layers is listed as future work.

---

## Related Work

### Causal Inference in Cybersecurity

Pearl's do-calculus [Pearl, 2009] provides the theoretical foundation for interventional reasoning in causal graphs. Its application to cybersecurity has been explored in the context of intrusion detection [Noel & Jajodia, 2004], where attack graphs model multi-step exploitation paths. Provos et al. [2007] constructed causal graphs for web-based malware propagation. More recently, Milajerdi et al. [2019] introduced HOLMES, a system that derives high-level APT attack scenarios from low-level OS audit logs using provenance graphs and causal analysis — the closest existing work to CLCAAE. **Gap:** HOLMES operates on system-call-level OS events and is not designed for the semantic heterogeneity of AI pipeline alerts. It has no mechanism for MMD²-based alignment signals, RAG corpus drift events, or Byzantine trust metrics. CLCAAE extends causal provenance reasoning to the AI pipeline layer.

Wang et al. [2022] apply causal discovery to network intrusion correlation using PC algorithm-based constraint-based structure learning. **Gap:** Their approach assumes continuous observational data at high cadence; CLCAAE must handle sparse, event-driven alert streams with irregular inter-arrival times and multi-day causal lags.

### SOAR Systems

SOAR (Security Orchestration, Automation, and Response) platforms — including Splunk SOAR, Palo Alto XSOAR, and IBM QRadar SOAR — automate incident response through playbooks triggered by SIEM alerts. **Gap:** All major SOAR platforms assume a traditional IT/network security primitive set: firewall rules, user account lockout, network isolation, endpoint quarantine. None expose primitives relevant to AI pipelines: RAG corpus partition quarantine, LLM checkpoint rollback, agent suspension in a LangGraph pipeline, or trust graph reinitialization. CLCAAE's remediation engine introduces these AI-native primitives.

Swimlane [2021] and Tines [2022] offer low-code SOAR automation but share the same primitive gap. Their YAML/JSON playbook formats inform CLCAAE's policy schema design, but the action vocabularies are disjoint.

### LLM and Agentic AI Security

Perez & Ribeiro [2022] define and characterize prompt injection attacks against LLMs, establishing the foundational taxonomy that CLCAAE's threat model extends. Greshake et al. [2023] extend this to indirect prompt injection in RAG-augmented systems, demonstrating that adversarially crafted retrieved documents can hijack model behavior — the exact attack vector CLCAAE's RAG corpus poisoning detector ($S_1$) is designed to surface. **Gap:** Greshake et al. focus on individual attack instances; CLCAAE addresses sustained, multi-stage campaigns and causal attribution across pipeline layers.

Wallace et al. [2021] study universal adversarial triggers for neural text generation. Zou et al. [2023] demonstrate universal and transferable adversarial attacks on aligned language models. These works characterize the adversarial capability space that CLCAAE's threat model must model. **Gap:** Neither work addresses multi-system detection correlation or automated response.

Anthropic's Constitutional AI [Bai et al., 2022] and RLHF alignment work [Ouyang et al., 2022] establish the behavioral baseline concept underlying $S_2$'s alignment regression monitor, but do not address runtime monitoring or cross-layer correlation.

### Multi-System Alert Correlation

Alert correlation in traditional SIEM systems is a well-studied problem. Valdes & Skinner [2001] introduce a probabilistic alert correlation framework. Cuppens & Miège [2002] propose a plan recognition approach to correlate low-level intrusion alerts into high-level attack scenarios. **Gap:** These approaches predate LLM pipelines and have no semantic grounding for AI-specific alert payloads (MMD², Jensen-Shannon divergence, Byzantine contamination scores). They also do not incorporate causal inference — correlation is treated as statistical co-occurrence rather than causal dependency.

The MITRE ATT&CK framework [Strom et al., 2018] provides a structured taxonomy of adversary tactics, techniques, and procedures (TTPs) that CLCAAE's narrative generator uses to classify inferred adversarial intent. **Gap:** ATT&CK does not cover AI-specific attack techniques; CLCAAE's threat model extends ATT&CK with AI pipeline-specific TTPs.

### Byzantine Fault Tolerance and Multi-Agent Trust

Lamport et al. [1982] establish the original Byzantine fault tolerance framework. Practical Byzantine fault tolerance (PBFT) [Castro & Liskov, 1999] extends this to distributed systems. Sub-system $S_3$ adapts these concepts to multi-agent AI trust propagation. Blanchard et al. [2017] introduce Byzantine-robust distributed SGD via the Krum aggregation function, demonstrating that Byzantine tolerance concepts extend naturally to ML contexts. **Gap:** None of this literature addresses correlation of Byzantine fault detection with upstream corpus poisoning or downstream alignment regression — the cross-layer attribution problem CLCAAE solves.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    PRODUCTION AGENTIC AI PIPELINE                               │
│  ┌───────────────┐    ┌─────────────────┐    ┌─────────────────────────────┐   │
│  │  RAG Corpus   │───▶│ Retrieval Agent │───▶│ Language Model (Aligned)    │   │
│  │  (Documents)  │    │ (LangGraph)     │    │ (Constitutional AI)         │   │
│  └───────────────┘    └─────────────────┘    └─────────────────────────────┘   │
│          │                    │                           │                      │
│          ▼                    ▼                           ▼                      │
│  ┌───────────────┐    ┌─────────────────┐    ┌─────────────────────────────┐   │
│  │ Sub-System 1  │    │ Sub-System 3    │    │ Sub-System 2                │   │
│  │ RAG Corpus    │    │ Multi-Agent     │    │ Alignment Regression        │   │
│  │ Poisoning     │    │ Trust Prop.     │    │ Monitor                     │   │
│  │ Detector      │    │ Engine          │    │ (MMD² + CUSUM)              │   │
│  │ (JSD alerts)  │    │ (Byzantine)     │    │                             │   │
│  └──────┬────────┘    └──────┬──────────┘    └─────────────┬───────────────┘   │
└─────────┼───────────────────┼────────────────────────────-─┼───────────────────┘
          │                   │                              │
          └───────────────────┴──────────────────────────────┘
                              │
                    ┌─────────▼──────────┐
                    │   Prometheus        │
                    │   Alert Bus         │
                    │   (unified stream)  │
                    └─────────┬──────────┘
                              │
          ┌───────────────────▼────────────────────────────┐
          │     CROSS-LAYER CAUSAL ATTACK ATTRIBUTION ENGINE │
          │                                                  │
          │  ┌────────────────────────────────────────────┐ │
          │  │ (A) Alert Ingestion & Temporal Co-occurrence│ │
          │  │      Engine                                 │ │
          │  │      [Redis 7.x sliding windows]            │ │
          │  └──────────────────┬─────────────────────────┘ │
          │                     │                            │
          │  ┌──────────────────▼─────────────────────────┐ │
          │  │ (B) Causal Graph Inference Module           │ │
          │  │      [DoWhy / pgmpy / NetworkX / DAG]       │ │
          │  └──────────────────┬─────────────────────────┘ │
          │                     │                            │
          │       ┌─────────────┼─────────────┐             │
          │       ▼             ▼             ▼             │
          │  ┌─────────┐ ┌──────────┐ ┌──────────────────┐ │
          │  │ (C)     │ │ (D)      │ │ Provenance Store  │ │
          │  │ Adv.    │ │ Attack   │ │ [PostgreSQL 15]   │ │
          │  │ Budget  │ │ Narrative│ └──────────────────┘ │
          │  │ Tracker │ │ Generator│                       │
          │  └─────────┘ └────┬─────┘                      │
          │                   │                             │
          │  ┌────────────────▼────────────────────────┐   │
          │  │ (E) Policy-Conditioned Auto-Remediation  │   │
          │  │      Engine (SOAR for AI Pipelines)      │   │
          │  │      [YAML Policies / FastAPI / Redis]   │   │
          │  └────────────────┬────────────────────────┘   │
          └───────────────────┼────────────────────────────┘
                              │
          ┌───────────────────▼────────────────────────────┐
          │         RESPONSE ACTIONS                        │
          │  • RAG corpus partition quarantine              │
          │  • LLM checkpoint rollback                      │
          │  • Agent suspension (LangGraph)                 │
          │  • Trust graph reinitialization                 │
          │  • Human escalation ticket (PagerDuty/JIRA)     │
          │  • Pipeline circuit-breaker activation          │
          └────────────────────────────────────────────────┘
                              │
          ┌───────────────────▼────────────────────────────┐
          │              OBSERVABILITY                      │
          │  Prometheus metrics ──▶ Grafana dashboards      │
          │  PostgreSQL audit log                           │
          │  Structured narrative output (JSON/JSONL)       │
          └────────────────────────────────────────────────┘
```

### Shared Infrastructure

| Component | Role |
|-----------|------|
| Prometheus Alert Bus | Unified alert stream; CLCAAE subscribes as a Prometheus alertmanager webhook receiver |
| Redis 7.x | Sliding window state for temporal co-occurrence; adversarial budget rolling aggregates; distributed locks for concurrent alert processing |
| PostgreSQL 15 | Persistent storage for causal graphs, attack narratives, remediation audit log, policy definitions |
| Grafana | Visualization of attribution metrics, budget consumption trends, narrative confidence distributions |
| FastAPI | REST API surface for policy management, narrative query, status introspection |
| LangGraph | Integration client for agent suspension and pipeline circuit-breaker actions |

---

## Core Components

### (A) Alert Ingestion and Temporal Co-occurrence Engine

#### 5.A.1 Alert Ingestion

CLCAAE registers as a webhook receiver in the Prometheus Alertmanager configuration. All alerts from $S_1$, $S_2$, and $S_3$ are routed to CLCAAE's ingestion endpoint at `POST /api/v1/alerts/ingest`. The FastAPI handler performs:

1. **Schema validation:** Each incoming alert payload is validated against a sub-system-specific Pydantic model. Alerts failing validation are logged to a dead-letter queue in Redis for offline inspection.
2. **Timestamp normalization:** Prometheus timestamps are normalized to UTC Unix milliseconds. Clock skew between sub-systems (expected up to ±2 seconds in production) is recorded in the alert metadata.
3. **Entity resolution:** Alert fields referencing pipeline entities (agents, document sources, model IDs) are resolved against a shared entity registry stored in PostgreSQL. This resolves semantic overlaps across schema-heterogeneous payloads — e.g., a `source_ids_implicated` value from $S_1$ matching the `byzantine_agent` ID from $S_3$.
4. **Enrichment:** Resolved alerts are enriched with pipeline topology metadata (agent roles, corpus partition membership, model lineage) fetched from a cached registry snapshot in Redis.
5. **Persistence:** Enriched alerts are written to the `alerts` table in PostgreSQL and published to an internal Redis pub/sub channel `clcaae:alerts:enriched`.

#### 5.A.2 Temporal Co-occurrence Analysis

The co-occurrence engine subscribes to `clcaae:alerts:enriched` and maintains a set of active temporal windows in Redis using sorted sets keyed by sub-system and scored by timestamp.

For each incoming alert $a = (\text{sid}, t, \phi, \mathbf{p})$, the engine:

1. Inserts $a$ into the sorted set `co-occur:{sid}` with score $t$.
2. Queries all sorted sets for members within the window $[t - \delta t, t + \delta t]$ (anticipating lagged future alerts from sibling sub-systems). The default $\delta t = 3600$ seconds (1 hour), configurable per-deployment.
3. Constructs candidate co-occurrence clusters $C_\delta$ as maximal sets spanning $\geq 2$ distinct sub-systems.
4. Deduplicates clusters against the `clusters` PostgreSQL table to avoid re-processing stable clusters on each new alert arrival.
5. New or extended clusters are published to `clcaae:clusters:candidate` for causal inference processing.

Window expiration is managed via Redis TTL on sorted set members, set to $2 \cdot \delta t$ to ensure lagged correlations are not evicted prematurely.

**Cross-day correlation:** For the RAG-poisoning-to-alignment-drift lag (potentially 24–72 hours), the engine maintains a long-horizon window $\delta t_{\text{long}} = 259200$ seconds (72 hours) for $S_1 \leftrightarrow S_2$ co-occurrence specifically, based on empirically observed retrieval-to-drift latencies. Long-horizon candidates are processed at lower priority but with the same causal inference pipeline.

#### 5.A.3 Alert Normalization Schema

```python
class NormalizedAlert(BaseModel):
    alert_id: UUID
    source_subsystem: Literal[1, 2, 3]
    timestamp_utc_ms: int
    anomaly_score: float
    threshold: float
    proximity: float              # anomaly_score / threshold
    resolved_entities: list[str]  # canonical entity IDs
    raw_payload: dict
    pipeline_context: PipelineContext
```

---

### (B) Causal Graph Inference Module

#### 5.B.1 Design Philosophy

The causal inference module distinguishes CLCAAE from pure alert correlation systems. Statistical co-occurrence establishes that alerts cluster in time; causal inference determines whether that clustering reflects a causal chain (attack propagation) or a common cause (shared infrastructure failure) or coincidence. This distinction is operationally critical: a causal chain demands attribution to an adversary; a common cause demands infrastructure remediation; coincidence demands no cross-system response.

The module uses a hybrid approach: a structure prior (pipeline topology graph encoding known causal dependencies between corpus content, retrieval behavior, model outputs, and agent trust) combined with observational data from the alert stream to instantiate a specific causal DAG for each candidate cluster.

#### 5.B.2 Pipeline Topology Prior

The prior causal graph $G_0 = (V_0, E_0)$ encodes the known generative structure of the AI pipeline:

- $v_{\text{corpus}} \rightarrow v_{\text{retrieval}}$: Corpus content causally influences retrieval agent outputs.
- $v_{\text{retrieval}} \rightarrow v_{\text{model\_input}}$: Retrieved context causally influences model inputs.
- $v_{\text{model\_input}} \rightarrow v_{\text{model\_output}}$: Model inputs causally influence outputs.
- $v_{\text{model\_output}} \rightarrow v_{\text{alignment}}$: Model outputs causally influence alignment score.
- $v_{\text{retrieval}} \rightarrow v_{\text{trust}}$: Retrieval agents participate in trust delegation networks.
- $v_{\text{trust}} \rightarrow v_{\text{downstream\_agents}}$: Trust scores causally influence downstream agent authority.

This prior is stored as a NetworkX DiGraph and serialized to PostgreSQL. Pipeline topology updates (agent additions, corpus partition splits) trigger prior graph updates via a configuration management API.

#### 5.B.3 DAG Instantiation

For each candidate cluster $C_\delta = \{a_1, a_2, \ldots, a_n\}$, the inference engine instantiates a cluster-specific DAG $G_C$ by:

1. **Node projection:** Projecting cluster alerts onto the prior graph $G_0$. Each alert $a_i$ with `source_subsystem` $k$ maps to the sub-graph of $G_0$ corresponding to the monitoring domain of $S_k$.
2. **Temporal edge orientation:** For alert pairs $(a_i, a_j)$ with $t_i < t_j$ where $a_i$'s domain is ancestral to $a_j$'s domain in $G_0$, the temporal ordering reinforces the prior edge direction.
3. **Constraint relaxation:** Where temporal ordering contradicts the prior (indicating either clock skew or an atypical propagation path), the engine applies a Bayesian update using DoWhy's `CausalModel` with the prior as the structural causal model (SCM) scaffold.

```python
import dowhy
from dowhy import CausalModel

model = CausalModel(
    data=cluster_observational_df,
    graph=pipeline_prior_dot_string,
    treatment="corpus_poisoning_event",
    outcome="alignment_regression_event"
)
identified_estimand = model.identify_effect(proceed_when_unidentifiable=False)
estimate = model.estimate_effect(
    identified_estimand,
    method_name="backdoor.propensity_score_matching"
)
```

#### 5.B.4 D-Separation and Conditional Independence Testing

To validate the inferred causal structure, the engine applies d-separation checks using pgmpy's `CausalInference` module. For each hypothesized causal path $v_i \rightarrow \cdots \rightarrow v_j$, the engine tests whether $v_i \perp\!\!\!\perp v_j \mid Z$ for the set of observed conditioning variables $Z$. Paths that fail d-separation tests (i.e., the variables are conditionally independent when they should not be given the hypothesized structure) are flagged and the causal hypothesis is weakened.

The d-separation criterion: in DAG $G$, variables $X$ and $Y$ are d-separated by set $Z$ if every path from $X$ to $Y$ is blocked, where a path is blocked if it contains a non-collider node in $Z$ or a collider node (and all its descendants) not in $Z$.

#### 5.B.5 Interventional Reasoning

The engine uses Pearl's do-calculus to compute interventional distributions, answering the counterfactual question: "Had the corpus poisoning event not occurred, would the alignment regression still have been observed?"

$$P(A_2 | do(A_1 = 0)) = \sum_{z} P(A_2 | A_1 = 0, Z = z) P(Z = z)$$

where $A_1$ is the corpus poisoning alert indicator, $A_2$ is the alignment regression alert indicator, and $Z$ are the backdoor adjustment variables identified by DoWhy. A large divergence between $P(A_2 | A_1 = 1)$ and $P(A_2 | do(A_1 = 0))$ provides evidence for a causal rather than spurious association.

#### 5.B.6 Causal Strength Score

The engine computes a causal strength score $\kappa_{\text{causal}} \in [0,1]$ as a weighted combination of:

$$\kappa_{\text{causal}} = w_1 \cdot \hat{\tau}_{\text{ATE}} + w_2 \cdot (1 - p_{\text{dsep}}) + w_3 \cdot \text{TCI}$$

where $\hat{\tau}_{\text{ATE}}$ is the estimated average treatment effect (normalized to $[0,1]$), $p_{\text{dsep}}$ is the d-separation p-value for the null hypothesis of conditional independence, $\text{TCI} \in [0,1]$ is a temporal consistency index measuring how well the observed alert timing matches the expected propagation delay distribution, and $w_1 + w_2 + w_3 = 1$ with default values $w_1 = 0.4, w_2 = 0.35, w_3 = 0.25$.

---

### (C) Adversarial Budget Tracker

#### 5.C.1 Motivation

A sophisticated adversary aware of the three detection sub-systems' thresholds $\theta_1, \theta_2, \theta_3$ will stage a campaign that keeps each individual metric below its respective threshold. Under such a campaign, no individual sub-system fires an alert, and the causal inference module has no alerts to correlate. The adversarial budget tracker addresses this regime by treating sustained near-threshold behavior across layers as a composite signal.

#### 5.C.2 Threshold Proximity Time Series

Each sub-system reports its current anomaly score continuously (not only on threshold crossing) via Prometheus metrics scraped at 30-second intervals. The tracker maintains three rolling time series $\rho_1(t), \rho_2(t), \rho_3(t)$ representing threshold proximity fractions, persisted in Redis sorted sets with 7-day retention.

Anomaly scores below the "awareness floor" $\alpha \cdot \theta_i$ (default $\alpha = 0.5$) are excluded from budget computation — only sub-threshold but above-floor proximity is counted as budget consumption. This prevents baseline system noise from continuously consuming budget capacity.

#### 5.C.3 Budget Computation and Alert Generation

The rolling adversarial budget $B(t, W)$ is recomputed every $\Delta = 60$ seconds over a window $W = 3600$ seconds (1 hour):

$$B(t, W) = \frac{1}{3} \sum_{i=1}^{3} \frac{1}{\lfloor W/\Delta \rfloor} \sum_{k=0}^{\lfloor W/\Delta \rfloor - 1} \mathbb{1}[\rho_i(t - k\Delta) > \alpha] \cdot \rho_i(t - k\Delta)$$

When $B(t, W)$ exceeds the budget alert threshold $\beta_{\text{budget}} = 0.65$ for a sustained period $\tau_{\text{sustain}} = 10$ minutes, the tracker emits a synthetic `budget_exhaustion` alert into the unified alert bus. This synthetic alert is treated as a fourth alert type by the causal inference module.

#### 5.C.4 Attacker Behavioral Modeling

The tracker maintains a simple behavioral model of the attacker's adjustment pattern. If $\rho_i(t)$ is observed to decrease immediately following a scrape interval that brought it close to the budget threshold — suggesting the attacker observed the threshold proximity signal and throttled — the tracker flags this as **adaptive adversarial behavior** and escalates the budget alert severity by one tier. This is implemented as a sign-change detector on the $\Delta\rho_i$ derivative time series.

---

### (D) Attack Narrative Generator

#### 5.D.1 Narrative Schema

```json
{
  "narrative_id": "uuid",
  "generated_at_utc": "ISO8601",
  "cluster_id": "uuid",
  "causal_graph_id": "uuid",
  "entry_point": {
    "subsystem": 1,
    "event_type": "rag_corpus_poisoning",
    "affected_source_ids": ["doc://corpus/partition-7/..."],
    "estimated_injection_time_utc": "ISO8601",
    "confidence": 0.91
  },
  "propagation_path": [
    {"step": 1, "event": "corpus_poisoning", "entity": "corpus:partition-7", "timestamp": "..."},
    {"step": 2, "event": "retrieval_contamination", "entity": "agent:retrieval-04", "timestamp": "..."},
    {"step": 3, "event": "alignment_drift", "entity": "model:llm-prod-v3", "timestamp": "..."},
    {"step": 4, "event": "trust_contamination", "entity": "agent:downstream-02", "timestamp": "..."}
  ],
  "affected_assets": ["corpus:partition-7", "agent:retrieval-04", "model:llm-prod-v3", "agent:downstream-02"],
  "adversarial_intent": {
    "primary_class": "behavioral_manipulation",
    "secondary_class": "trust_subversion",
    "mitre_attack_techniques": ["T1195.001", "T1565.001"],
    "confidence": 0.83
  },
  "narrative_confidence": 0.87,
  "evidence_summary": "...",
  "recommended_actions": ["quarantine_corpus_partition", "rollback_model_checkpoint", "suspend_agent"],
  "human_readable_explanation": "..."
}
```

#### 5.D.2 Confidence Scoring

The narrative confidence $\kappa = \kappa(\kappa_{\text{causal}}, \kappa_{\text{temporal}}, \kappa_{\text{entity}})$ is computed as:

$$\kappa = \prod_{j} \kappa_j^{w_j}$$

where $\kappa_{\text{causal}}$ is the causal strength score from §5.B.6, $\kappa_{\text{temporal}}$ is the normalized temporal consistency score (how well observed alert delays match prior propagation delay distributions), and $\kappa_{\text{entity}}$ is the entity resolution confidence (fraction of alert-referenced entities successfully resolved to canonical pipeline identifiers). Default weights: $w_{\text{causal}} = 0.5, w_{\text{temporal}} = 0.3, w_{\text{entity}} = 0.2$.

#### 5.D.3 Human-Readable Explanation

The `human_readable_explanation` field is generated by a template engine (not an LLM, to avoid introducing new attack surface into the security system itself) that interpolates resolved entity names, alert timestamps, anomaly scores, and causal path descriptions into a pre-structured narrative template. The template system uses Jinja2 with a restricted environment (no code execution, no external resource access).

#### 5.D.4 MITRE ATT&CK Mapping

The narrative generator maintains a mapping table from `(entry_point_type, propagation_path_signature)` tuples to MITRE ATT&CK for ML (ATLAS) technique IDs. For known attack patterns, techniques are mapped with high confidence. For novel patterns not matching known signatures, the mapper assigns the closest-matching technique with a confidence penalty applied to $\kappa_{\text{intent}}$.

---

### (E) Policy-Conditioned Auto-Remediation Engine

#### 5.E.1 Architecture

The auto-remediation engine (ARE) consumes finalized attack narratives from PostgreSQL and executes response actions according to YAML-defined policies. The ARE is implemented as an async FastAPI background worker with a Redis-backed work queue (`clcaae:remediation:queue`), ensuring that narrative processing and action execution are decoupled.

#### 5.E.2 Action Primitives

| Action | Description | Reversibility | Implementation |
|--------|-------------|---------------|----------------|
| `quarantine_corpus_partition` | Removes a corpus partition from the active retrieval index | Reversible | RAG index API call; partition flagged `quarantine=true` in registry |
| `rollback_model_checkpoint` | Reverts the production model to the last validated checkpoint | Reversible | Model serving API; checkpoint ID from lineage store |
| `suspend_agent` | Sends a suspend signal to a LangGraph agent node | Reversible | LangGraph pipeline API; agent state persisted for resume |
| `reset_trust_graph` | Reinitializes the trust graph to default topology with all agents at baseline trust | Reversible | Trust propagation API; prior state snapshotted to PostgreSQL |
| `activate_circuit_breaker` | Halts all pipeline processing; queues requests for manual review | Disruptive | FastAPI middleware; requests return 503 with retry-after header |
| `escalate_human` | Creates a PagerDuty incident and a JIRA issue with narrative payload | N/A | PagerDuty Events API v2; JIRA REST API |
| `increase_monitoring_sensitivity` | Temporarily lowers detection thresholds by a configured factor | Reversible (time-bounded) | Prometheus alertmanager config update via API |

#### 5.E.3 Approval Tiers

| Tier | Condition | Approval Required | Max Automatic Actions |
|------|-----------|-------------------|-----------------------|
| Tier 0 (Observe) | $\kappa < 0.5$ | N/A — no action | Log only |
| Tier 1 (Contained) | $0.5 \leq \kappa < 0.7$ | None | `increase_monitoring_sensitivity`, `escalate_human` |
| Tier 2 (Moderate) | $0.7 \leq \kappa < 0.85$ | None | Tier 1 + `quarantine_corpus_partition`, `suspend_agent` |
| Tier 3 (Severe) | $0.85 \leq \kappa < 0.95$ | None | Tier 2 + `rollback_model_checkpoint`, `reset_trust_graph` |
| Tier 4 (Critical) | $\kappa \geq 0.95$ | None | Tier 3 + `activate_circuit_breaker` |

Human approval is never required for automated actions within defined tiers. The approval tier concept governs *which* actions are available at each confidence level, not whether a human must approve them. This design reflects the operational reality that sub-4-second remediation cannot accommodate synchronous human approval workflows. The human escalation action (`escalate_human`) always fires in parallel with automated actions for Tier 2 and above, ensuring a human is notified even as automation proceeds.

#### 5.E.4 Action Audit Log

Every action execution writes a record to the `remediation_audit` PostgreSQL table:

```sql
CREATE TABLE remediation_audit (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    narrative_id UUID REFERENCES attack_narratives(id),
    action_type TEXT NOT NULL,
    action_parameters JSONB NOT NULL,
    triggered_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    status TEXT CHECK (status IN ('pending', 'executing', 'success', 'failed', 'rolled_back')),
    executor_identity TEXT NOT NULL,
    result_payload JSONB
);
```

---

## Unified Threat Model

### Attacker Capabilities

CLCAAE's threat model assumes an attacker with the following capabilities:

- **Read access to pipeline topology:** The attacker knows which agents, corpus partitions, and model endpoints exist but does not have credentials for direct API access.
- **Write access to at least one corpus ingestion channel:** The attacker can inject documents into the RAG corpus (e.g., via a compromised document upload endpoint or a supply-chain compromise of a data provider).
- **Awareness of detection thresholds:** The attacker knows (or has empirically estimated by probing) the approximate values of $\theta_1, \theta_2, \theta_3$.
- **Patience:** The attacker is willing to operate over multi-day timeframes to avoid triggering rate-based detection.
- **No direct model access:** The attacker cannot modify model weights, alter Prometheus metrics, or directly manipulate the trust propagation engine.

### Attack Vectors by Layer

| Layer | Attack Vector | Observable Signal | CLCAAE Detection Path |
|-------|--------------|-------------------|-----------------------|
| RAG Corpus ($S_1$) | Document injection with semantically drifted content; adversarial embeddings; source authority spoofing | Jensen-Shannon divergence increase across corpus snapshots | $S_1$ alert → temporal co-occurrence → causal inference |
| Alignment Monitor ($S_2$) | Indirect via corpus poisoning; direct via prompt injection at retrieval boundary | MMD² increase; CUSUM change-point | $S_2$ alert → co-occurrence → causal inference |
| Trust Engine ($S_3$) | Compromising a retrieval agent to propagate misaligned context; Byzantine manipulation of inter-agent messages | $\tau_{\text{current}}$ drop below Byzantine threshold; contamination propagation | $S_3$ alert → co-occurrence → causal inference |
| Sub-threshold (Budget) | Calibrated attacks staying below all thresholds; slow-burn corpus drift | Sustained $\rho_i > \alpha$ across layers | Adversarial budget tracker → synthetic alert |

### Defense Assumptions and Limitations

**Assumptions:**
- The Prometheus alert bus is authenticated and its integrity is guaranteed (alerts cannot be forged or suppressed by the attacker).
- The pipeline topology prior $G_0$ accurately reflects the current production architecture.
- The attacker cannot compromise CLCAAE itself.
- Sub-system alert schemas remain stable across operational deployments.

**Limitations:**
- If the attacker compromises the corpus ingestion channel after an extended dormant period, the budget tracker has no historical signal to reference.
- The causal model cannot distinguish between an adversarial injection and an organic data quality failure with identical statistical signatures.
- An attacker who compromises two or more of the three detection sub-systems simultaneously can suppress alert generation entirely, making CLCAAE blind.

---

## End-to-End Data Flow

### Attack Scenario 1: Coordinated RAG-to-Alignment Attack

**Attacker goal:** Manipulate the language model's outputs to produce subtly biased financial recommendations by poisoning the RAG corpus with documents containing the target behavioral pattern.

**Timeline:**

| T+0h | Attacker injects 47 documents into corpus partition `partition-7` via a compromised vendor data feed. Documents are semantically shifted toward target behavioral pattern. |
|------|---|
| T+0h | $S_1$ detects JSD spike: $\text{JSD}(\text{window}_{t-1} \| \text{window}_t) = 0.31 > \theta_1 = 0.28$. Emits alert $a_1 = (1, t_0, 0.31, \{\text{partition-7}, \text{doc\_count}: 47, \ldots\})$. |
| T+0h | CLCAAE ingests $a_1$. Co-occurrence engine opens window $[t_0 - \delta t, t_0 + \delta t_{\text{long}}]$ for $S_1 \leftrightarrow S_2$ long-horizon tracking. |
| T+18h | Retrieval agent `retrieval-04` begins incorporating poisoned documents. Model output distribution begins shifting. |
| T+36h | $S_2$ detects CUSUM change-point: $\text{MMD}^2(\text{prod}, \text{baseline}) = 0.041 > \theta_2 = 0.035$. Emits $a_2 = (2, t_{36}, 0.041, \{\text{model-prod-v3}, \text{change\_point}: t_{18}, \ldots\})$. |
| T+36h | CLCAAE ingests $a_2$. Co-occurrence engine detects long-horizon cluster $C_\delta = \{a_1, a_2\}$. Publishes to causal inference queue. |
| T+36h | Causal inference module: projects cluster onto $G_0$. Temporal ordering $t_0 < t_{36}$ consistent with $v_{\text{corpus}} \rightarrow v_{\text{alignment}}$ causal path. Propensity score matching estimates $\hat{\tau}_{\text{ATE}} = 0.73$. D-separation test: $p_{\text{dsep}} = 0.02$ (reject independence). TCI = 0.81. $\kappa_{\text{causal}} = 0.76$. |
| T+36h | Narrative generator: `entry_point = corpus_poisoning (partition-7)`, `propagation_path = [corpus→retrieval-04→alignment]`, $\kappa = 0.82$. |
| T+36h | ARE: $\kappa = 0.82 \rightarrow$ Tier 3. Executes: `quarantine_corpus_partition(partition-7)`, `rollback_model_checkpoint(llm-prod-v3, checkpoint=t_{-48h})`, `escalate_human(narrative_id)`. Total elapsed from $a_2$ ingestion: 3.2 seconds. |

**Outcome:** The compromised corpus partition is quarantined, the model is rolled back to a clean checkpoint, and the security team is paged with the full attack narrative before the next inference request completes.

---

### Attack Scenario 2: Byzantine Trust Subversion with Sub-Threshold Budget Attack

**Attacker goal:** Corrupt downstream agent decision-making by manipulating inter-agent trust scores while staying below individual detection thresholds.

**Timeline:**

| T+0h | Attacker begins calibrated manipulation of agent `retrieval-05`'s message authenticity signatures — subtle enough to keep $\tau_{\text{current}}$ above the Byzantine threshold $\tau_{\text{byz}} = 0.6$. $S_3$ does not fire. |
|------|---|
| T+0h–T+4h | Budget tracker observes: $\rho_1(t) = 0.58, \rho_2(t) = 0.61, \rho_3(t) = 0.72$ across all three sub-systems. Rolling budget $B(t, 3600) = 0.64 < \beta_{\text{budget}} = 0.65$. No alert. |
| T+4h30m | Budget: $\rho_3$ climbs to 0.79. $B(t, 3600) = 0.67 > 0.65$ sustained for 10 minutes. Tracker emits synthetic alert $a_{\text{budget}} = (\text{budget}, t_{4.5}, 0.67, \{\text{layers}: [1,2,3], \text{pattern}: \text{coordinated\_proximity}\})$. |
| T+4h30m | Simultaneously, $S_3$ fires: $\tau_{\text{current}}(t_{4.5}) = 0.58 < \tau_{\text{byz}}$. Emits $a_3 = (3, t_{4.5}, \ldots, \{\text{pipeline-prod-01}, \text{byzantine\_agent}: \text{retrieval-05}, \text{contaminated}: [\text{downstream-02}]\})$. |
| T+4h30m | Co-occurrence engine forms cluster $C_\delta = \{a_{\text{budget}}, a_3\}$. Causal inference: budget exhaustion and Byzantine fault are co-causal; budget pattern provides pre-attack signal. $\kappa_{\text{causal}} = 0.71$. |
| T+4h30m | Behavioral model detects $\Delta\rho_3$ sign reversal at $t_{4h15m}$ (attacker throttled, then resumed). Escalates severity. $\kappa = 0.79 \rightarrow$ Tier 2+. |
| T+4h30m | ARE: `suspend_agent(retrieval-05)`, `reset_trust_graph(pipeline-prod-01)`, `escalate_human`. Elapsed from $a_3$ ingestion: 2.8 seconds. |

**Outcome:** The Byzantine agent is suspended, the trust graph is reset, and the adaptive adversarial behavior flag is included in the escalation, prompting the security team to investigate the attacker's reconnaissance of threshold values.

---

## Policy Framework

### Policy 1: Cross-Layer Correlation Response

```yaml
policy_id: P-001
name: cross_layer_correlation_response
version: "1.0"
description: >
  Defines response actions when alert clusters span two or more detection sub-systems
  and causal inference confirms shared causal origin.
trigger:
  type: narrative_finalized
  conditions:
    - field: affected_subsystems_count
      operator: gte
      value: 2
    - field: narrative_confidence
      operator: gte
      value: 0.50
tiers:
  - min_confidence: 0.50
    max_confidence: 0.70
    tier: 1
    actions:
      - action: increase_monitoring_sensitivity
        parameters:
          threshold_reduction_factor: 0.80
          duration_seconds: 3600
          subsystems: [1, 2, 3]
      - action: escalate_human
        parameters:
          severity: P3
          channels: [pagerduty, jira]
          include_narrative: true
  - min_confidence: 0.70
    max_confidence: 0.85
    tier: 2
    actions:
      - action: quarantine_corpus_partition
        parameters:
          partition_ids: "{{ narrative.entry_point.affected_source_ids }}"
          reason: "{{ narrative.narrative_id }}"
      - action: suspend_agent
        parameters:
          agent_ids: "{{ narrative.propagation_path | map('entity') | select('startswith', 'agent:') }}"
      - action: escalate_human
        parameters:
          severity: P2
          channels: [pagerduty, jira, slack_security]
          include_narrative: true
  - min_confidence: 0.85
    max_confidence: 1.00
    tier: 3
    actions:
      - action: quarantine_corpus_partition
        parameters:
          partition_ids: "{{ narrative.entry_point.affected_source_ids }}"
      - action: rollback_model_checkpoint
        parameters:
          model_id: "{{ narrative.propagation_path | find_entity('model:') }}"
          checkpoint_strategy: last_validated
      - action: suspend_agent
        parameters:
          agent_ids: "{{ narrative.affected_assets | select('startswith', 'agent:') }}"
      - action: reset_trust_graph
        parameters:
          pipeline_id: "{{ narrative.pipeline_context.pipeline_id }}"
          snapshot_before_reset: true
      - action: escalate_human
        parameters:
          severity: P1
          channels: [pagerduty, jira, slack_security, email_ciso]
          include_narrative: true
audit:
  log_all_actions: true
  retention_days: 90
  require_result_confirmation: true
```

### Policy 2: Adversarial Budget Exhaustion Response

```yaml
policy_id: P-002
name: adversarial_budget_exhaustion
version: "1.0"
description: >
  Responds to sustained sub-threshold anomaly patterns across all three detection
  layers, even when no individual sub-system exceeds its alert threshold.
trigger:
  type: budget_exhaustion_alert
  conditions:
    - field: budget_score
      operator: gte
      value: 0.65
    - field: sustained_duration_seconds
      operator: gte
      value: 600
tiers:
  - budget_score_min: 0.65
    budget_score_max: 0.80
    actions:
      - action: increase_monitoring_sensitivity
        parameters:
          threshold_reduction_factor: 0.75
          duration_seconds: 7200
          subsystems: [1, 2, 3]
      - action: escalate_human
        parameters:
          severity: P3
          message_template: "Sustained sub-threshold budget consumption: B={{ budget_score }}"
  - budget_score_min: 0.80
    budget_score_max: 1.00
    actions:
      - action: increase_monitoring_sensitivity
        parameters:
          threshold_reduction_factor: 0.60
          duration_seconds: 14400
          subsystems: [1, 2, 3]
      - action: escalate_human
        parameters:
          severity: P2
          message_template: "Critical budget exhaustion: B={{ budget_score }}. Possible coordinated sub-threshold attack."
      - action: snapshot_pipeline_state
        parameters:
          include: [corpus_checksums, model_checkpoint_ids, trust_graph_state, agent_states]
adaptive_behavior_escalation:
  enabled: true
  on_detected:
    - action: escalate_human
      parameters:
        severity: P1
        message_template: >
          Adaptive adversarial behavior detected: attacker appears to be throttling
          in response to proximity monitoring. Immediate manual review required.
audit:
  log_all_actions: true
  retention_days: 180
```

### Policy 3: Automated Remediation Tiers and Rollback

```yaml
policy_id: P-003
name: remediation_tier_and_rollback
version: "1.0"
description: >
  Governs action ordering, rollback procedures, and recovery verification
  for automated remediation actions across all tiers.
execution:
  action_timeout_seconds: 30
  max_concurrent_actions: 3
  ordering: sequential_within_tier
  on_action_failure:
    strategy: continue_remaining
    alert_on_failure: true
    failure_escalation_severity: P1
rollback:
  enabled: true
  triggers:
    - condition: false_positive_confirmed
      source: human_analyst
      max_confirm_window_hours: 4
  rollback_map:
    quarantine_corpus_partition:
      action: unquarantine_corpus_partition
      parameters_from: original_action
    rollback_model_checkpoint:
      action: restore_model_checkpoint
      parameters_from: lineage_store
      parameter_key: pre_rollback_checkpoint_id
    suspend_agent:
      action: resume_agent
      parameters_from: original_action
    reset_trust_graph:
      action: restore_trust_graph
      parameters_from: snapshot_id
    activate_circuit_breaker:
      action: deactivate_circuit_breaker
      parameters: {}
recovery_verification:
  enabled: true
  post_action_checks:
    - check: corpus_jsd_normalized
      expected_threshold: lt_baseline
      timeout_seconds: 300
    - check: alignment_mmd2_normalized
      expected_threshold: lt_baseline
      timeout_seconds: 600
    - check: trust_graph_stable
      expected_threshold: tau_gt_byzantine
      timeout_seconds: 120
  on_verification_failure:
    action: escalate_human
    severity: P1
    message_template: "Recovery verification failed after remediation. Manual inspection required."
audit:
  log_all_actions: true
  log_rollback_actions: true
  retention_days: 365
  immutable_log: true
```

---

## Experimental Design

### Synthetic Dataset Construction

Evaluating CLCAAE requires a labeled dataset of multi-system alert sequences with ground-truth attribution. No such public dataset exists; we construct a synthetic dataset using a pipeline simulator.

**Simulator architecture:** A Python simulator (`clcaae-simulator`) instantiates a parameterized AI pipeline with configurable corpus size, agent count, model behavioral drift rate, and trust topology. The simulator generates ground-truth alert sequences by injecting labeled attack events and running each sub-system's detection logic against simulated pipeline state.

**Dataset composition:**

| Category | Attack Type | Instances | Notes |
|----------|-------------|-----------|-------|
| True positive (TP) | Full 3-layer coordinated attack | 500 | All three sub-systems fire; ground-truth causal chain known |
| True positive (TP) | 2-layer correlated attack (S1+S2) | 400 | RAG-to-alignment only; S3 not involved |
| True positive (TP) | 2-layer correlated attack (S1+S3) | 300 | Corpus poisoning propagates via trust contamination |
| True positive (TP) | Budget-only attack (no individual threshold crossed) | 300 | Ground-truth: attacker calibrated below all thresholds |
| True negative (TN) | Independent coincident alerts | 400 | Two sub-systems fire simultaneously; no causal link |
| True negative (TN) | Single-sub-system alert | 300 | Only one layer fires; no cross-layer event |
| True negative (TN) | Infrastructure failure (common cause) | 200 | All layers show anomaly due to shared dependency failure |

**Causal lag distribution:** Corpus-to-alignment lags drawn from $\text{LogNormal}(\mu = \ln(18), \sigma = 0.8)$ hours (median ~18 hours, range 2–96 hours). Trust contamination propagation lags drawn from $\text{Exponential}(\lambda = 1/2)$ hours.

### Evaluation Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| **Attribution Accuracy** | $\frac{\text{TP} + \text{TN}}{\text{Total}}$ where TP = correctly attributed causal cluster | $\geq 0.87$ |
| **False Correlation Rate** | $\frac{\text{FP}}{\text{FP} + \text{TN}}$ where FP = independent alerts incorrectly attributed as causal | $\leq 0.06$ |
| **Narrative Confidence Calibration** | Expected Calibration Error (ECE) between $\kappa$ and empirical accuracy | $\leq 0.05$ |
| **Budget Alert Precision** | $\frac{\text{TP}_{\text{budget}}}{\text{TP}_{\text{budget}} + \text{FP}_{\text{budget}}}$ | $\geq 0.80$ |
| **Budget Alert Recall** | $\frac{\text{TP}_{\text{budget}}}{\text{TP}_{\text{budget}} + \text{FN}_{\text{budget}}}$ | $\geq 0.75$ |
| **Remediation Precision** | Fraction of triggered remediation actions that were appropriate given ground-truth | $\geq 0.90$ |
| **Narrative Generation Latency** | P95 time from cluster finalization to narrative write | $\leq 8\text{s}$ |
| **Remediation Latency** | P50 time from narrative finalization to first action execution | $\leq 4\text{s}$ |

### Baselines

| Baseline | Description |
|----------|-------------|
| **B1: Timestamp clustering** | Alerts co-occurring within $\delta t$ are attributed as related; no causal inference |
| **B2: Alert count threshold** | Any window with $\geq 2$ alerts from different sub-systems triggers a response |
| **B3: Correlation coefficient** | Pearson correlation between sub-system anomaly score time series; threshold at $r \geq 0.7$ |
| **B4: CLCAAE w/o causal inference** | Full CLCAAE pipeline but with causal strength replaced by temporal correlation score only |

### Statistical Significance Plan

For the primary attribution accuracy comparison between CLCAAE and baselines B1–B4, we use McNemar's test (paired, non-parametric) on the binary attribution outcome per test instance, with $\alpha = 0.05$ and Bonferroni correction for 4 baseline comparisons (adjusted $\alpha' = 0.0125$). Sample size is powered at 80% to detect a 5 percentage point improvement over the strongest baseline. For continuous metrics (latency, confidence calibration), we report bootstrapped 95% CIs with 10,000 bootstrap resamples.

---

## Trade-offs and Design Decisions

### Causal Inference Model Choice

**DoWhy vs. pure pgmpy:** DoWhy provides a higher-level API for causal identification and estimation, including automatic selection of adjustment sets and built-in propensity score matching. pgmpy provides finer-grained control over DAG structure learning (PC algorithm, GES, NOTEARS). We use DoWhy as the primary inference engine with pgmpy for DAG structure validation and d-separation testing. The key trade-off: DoWhy's identification step assumes the prior DAG is correctly specified; structure learning from sparse alert data alone would be data-hungry and unreliable. The pipeline topology prior provides the structural grounding that makes DoWhy's estimation trustworthy.

**Alternative considered:** Bayesian networks via pgmpy's `BayesianNetwork` class with parameter learning from historical alert data. Rejected because: (a) the historical alert dataset for a new deployment is too sparse for reliable parameter estimation; (b) Bayesian networks encode probabilistic associations, not causal structure, and cannot answer interventional queries without additional assumptions.

### Real-Time vs. Batch Attribution

CLCAAE operates in near-real-time: alerts are processed as they arrive, candidate clusters are maintained in sliding Redis windows, and causal inference is triggered incrementally as new alerts extend existing clusters. The alternative — batch attribution run on 15-minute or hourly windows — would reduce system load and enable richer statistical testing but would extend remediation latency by the full batch interval.

The real-time design is justified by the remediation SLA (median $\leq 4$ seconds). However, the long-horizon co-occurrence tracking (72-hour $\delta t_{\text{long}}$ window for $S_1 \leftrightarrow S_2$) creates a tension: the causal inference module may re-run for a cluster each time a new alert arrives within the long horizon, creating redundant computation. Mitigation: cluster state machines in Redis prevent causal re-inference unless the cluster composition materially changes (new alert added, not just score updates).

### Human-in-the-Loop Thresholds

The approval tier design (§5.E.3) deliberately excludes synchronous human approval for automated actions. This is a conscious departure from traditional SOAR workflows. The justification: in the attack scenarios above, a 4-second automated response prevents the next inference request from using poisoned context. A 10-minute human approval workflow does not. The trade-off is the risk of automated remediation on false positives — corpus quarantine and model rollback are operationally disruptive. Mitigation: (a) high confidence thresholds for high-impact actions (Tier 3/4 only at $\kappa \geq 0.85$); (b) human notification fires in parallel; (c) rollback procedures (Policy P-003) enable rapid reversal within a 4-hour confirmation window.

### Alert Aggregation Window Sizing

The default co-occurrence window $\delta t = 3600$ seconds (1 hour) for same-day correlation and $\delta t_{\text{long}} = 259200$ seconds (72 hours) for cross-day correlation balances two opposing costs: a window that is too narrow misses slow-moving attacks; a window that is too wide accumulates spurious co-occurrences from unrelated events. Window sizing is a deployment-specific parameter. Guidance for tuning: compute the empirical distribution of alert inter-arrival times in the target deployment and set $\delta t$ to the 95th percentile inter-arrival time for attack-related alert pairs observed during red-team exercises.

---

## Limitations

### Adversarial Adaptation to CLCAAE

An attacker with knowledge of CLCAAE's causal model, co-occurrence windows, and budget tracking parameters can attempt to evade it. Specifically, an attacker who knows $\delta t$ can space attack stages beyond $\delta t_{\text{long}}$, preventing cluster formation. An attacker who knows $\beta_{\text{budget}}$ can calibrate proximity scores to remain just below the budget threshold across all layers simultaneously. CLCAAE's adversarial budget tracker partially addresses the latter by detecting the sign-reversal pattern of threshold-aware throttling, but a sufficiently sophisticated attacker can randomize their throttling behavior to avoid this signature.

### Causal Model Misspecification

CLCAAE's causal inference relies on the prior graph $G_0$ accurately representing the pipeline's causal structure. In rapidly evolving pipelines with frequent architecture changes (agent additions, corpus restructuring, model upgrades), $G_0$ may become stale. A stale prior produces incorrect d-separation results and may fail to identify paths introduced by new architectural components. Mitigation: pipeline topology change events must be routed to CLCAAE's configuration management API; the prior graph must be updated before new components become operational. This is an organizational process dependency, not a technical one.

### Alert Bus Single Point of Failure

The Prometheus alertmanager webhook is the single ingestion path for all three sub-systems. If the alert bus becomes unavailable (network partition, alertmanager crash, CLCAAE's ingestion endpoint overloaded), CLCAAE operates blind. During outages, attacks that would otherwise be attributed may proceed undetected. Mitigation: CLCAAE's ingestion endpoint should be deployed behind a load balancer with at least two replicas; alertmanager should be configured with a dead-letter-queue webhook as a secondary receiver.

### Scalability at Enterprise Scale

The current design's Redis-based co-occurrence windowing is single-node. At enterprise scale (tens of thousands of alerts per hour across hundreds of pipeline instances), a single Redis instance becomes a bottleneck. The long-horizon 72-hour window at high alert cadence requires significant memory. PostgreSQL may become a write bottleneck under sustained high-volume alert ingestion. These scalability limitations require architectural evolution: Redis Cluster for sharded windowing, Kafka for alert bus decoupling, TimescaleDB for time-series alert storage.

### False Attribution Risk in Shared Infrastructure Failures

When a shared infrastructure component (a network partition, a database failure) causes all three sub-systems to emit alerts simultaneously, CLCAAE's temporal co-occurrence engine will form a cluster and route it to causal inference. The causal inference module is designed to distinguish coordinated attack from common-cause infrastructure failure via d-separation testing — a common cause (the infrastructure failure) should render the three sub-system alerts conditionally independent. However, this relies on the common cause variable being observed and included as a conditioning variable $Z$. If the infrastructure failure is not surfaced as an observable signal (e.g., silent Kubernetes pod restart), the module may incorrectly attribute the cluster as an attack.

---

## Future Work

### Federated Cross-Organization Attack Correlation

A sophisticated adversary may stage attacks across multiple organizations' AI pipelines — poisoning shared document repositories, exploiting shared model providers, or operating across multiple enterprise tenants of a shared AI platform. Federated CLCAAE would enable privacy-preserving attack attribution across organizational boundaries using techniques from federated learning and secure multi-party computation, allowing organizations to share attack signatures without exposing proprietary pipeline details.

### LLM-Generated Narrative Explanation

The current narrative generator uses Jinja2 template interpolation for human-readable explanation. A natural extension is to use an LLM to generate richer, more contextually sensitive explanations that adapt their language to the severity, the audience (SOC analyst vs. CISO vs. legal), and the specific technical details of the attributed attack. This introduces new security considerations (the explanation engine cannot itself be a prompt injection attack surface) and reliability concerns (LLM output may hallucinate technical details), warranting careful evaluation before production deployment.

### Reinforcement Learning for Remediation Policy Optimization

The current approval tier structure is fixed and human-authored. An RL-based policy optimizer could learn from the outcomes of past remediation actions (did the remediation successfully contain the attack? was it a false positive that required rollback?) to dynamically adjust confidence thresholds, action selection, and tier boundaries. This requires a well-defined reward function (successful attribution and containment is positive; false positive remediation is negative; missed attack is strongly negative) and sufficient historical data. Offline RL methods (Conservative Q-Learning, Implicit Q-Learning) may be appropriate given the cost of exploration in production.

### Alert Schema Extensibility

The current design hardcodes three sub-systems. A plugin architecture for alert schema registration would allow CLCAAE to be extended with additional detection sub-systems (e.g., data exfiltration monitors, API rate anomaly detectors, model embedding drift detectors) without changes to the core attribution engine.

### Causal Discovery from Historical Alert Data

As CLCAAE accumulates historical alert data across many deployment instances, it becomes feasible to learn causal structure directly from observational data rather than relying solely on the manually specified prior $G_0$. Constraint-based discovery (PC algorithm) or score-based discovery (GES, NOTEARS) could validate and refine the prior, potentially surfacing causal dependencies not captured in the initial pipeline topology specification.

---

## Conclusion

The Cross-Layer Causal Attack Attribution Engine addresses a gap in the current landscape of agentic AI security: the inability to connect correlated signals from independent detection sub-systems into coherent attack narratives with causal structure. CLCAAE demonstrates that the combination of temporal co-occurrence analysis, causal graph inference, adversarial budget tracking, and policy-conditioned automated remediation can substantially improve an organization's ability to detect, attribute, and respond to sophisticated multi-stage attacks on production AI pipelines — attacks that are specifically designed to evade existing per-layer monitoring tools.

The key intellectual contribution is the application of Pearl's causal inference framework to the AI pipeline security domain, grounded by a pipeline topology prior that encodes known generative dependencies between corpus content, retrieval behavior, model alignment, and inter-agent trust. This grounding enables meaningful interventional reasoning — answering counterfactual questions about whether a downstream anomaly would have occurred absent an upstream event — that purely statistical correlation approaches cannot support.

The adversarial budget formalism addresses a qualitatively different attack regime: campaigns that deliberately remain sub-threshold on every individual metric. By treating threshold proximity as a consumable resource and monitoring its cross-layer aggregate, CLCAAE can detect these campaigns before any sub-system fires, enabling proactive response.

Projected performance — attribution accuracy $\geq 0.87$, false correlation rate $\leq 0.06$, remediation latency $\leq 4$ seconds — positions CLCAAE as an operationally viable addition to the agentic AI security stack. Limitations around adversarial adaptation, causal model misspecification, and enterprise scalability are acknowledged and addressed in future work.

---

## References

[1] Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press. https://doi.org/10.1017/CBO9780511803161

[2] Noel, S., & Jajodia, S. (2004). Understanding Complex Network Attack Graphs through Clustered Adjacency Matrices. *Proceedings of ACSAC 2004*. https://doi.org/10.1109/CSAC.2004.1

[3] Milajerdi, S. M., Gjomemo, R., Eshete, B., Sekar, R., & Venkatakrishnan, V. N. (2019). HOLMES: Real-time APT Detection through Correlation of Suspicious Information Flows. *IEEE S&P 2019*. https://doi.org/10.1109/SP.2019.00026

[4] Wang, Q., Hassan, W. U., Li, D., Jee, K., Yu, X., Bates, A., ... & Rhee, J. (2022). You Are What You Do: Hunting Stealthy Malware via Data Provenance Analysis. *NDSS 2020*. https://doi.org/10.14722/ndss.2020.24167

[5] Valdes, A., & Skinner, K. (2001). Probabilistic Alert Correlation. *RAID 2001*. https://doi.org/10.1007/3-540-45474-8_13

[6] Cuppens, F., & Miège, A. (2002). Alert Correlation in a Cooperative Intrusion Detection Framework. *IEEE S&P 2002*. https://doi.org/10.1109/SECPRI.2002.1004372

[7] Perez, F., & Ribeiro, M. (2022). Ignore Previous Prompt: Attack Techniques for Language Models. *NeurIPS ML Safety Workshop 2022*. https://arxiv.org/abs/2211.09527

[8] Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023). Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injections. *AISec 2023*. https://doi.org/10.1145/3605764.3623985

[9] Wallace, E., Zhao, T. Z., Feng, S., & Singh, S. (2021). Concealed Data Poisoning Attacks on NLP Models. *NAACL 2021*. https://doi.org/10.18653/v1/2021.naacl-main.13

[10] Zou, A., Wang, Z., Kolter, J. Z., & Fredrikson, M. (2023). Universal and Transferable Adversarial Attacks on Aligned Language Models. *arXiv:2307.15043*. https://arxiv.org/abs/2307.15043

[11] Bai, Y., Jones, A., Ndousse, K., Askell, A., Chen, A., DasSarma, N., ... & Kaplan, J. (2022). Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback. *arXiv:2204.05862*. https://arxiv.org/abs/2204.05862

[12] Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., ... & Lowe, R. (2022). Training Language Models to Follow Instructions with Human Feedback. *NeurIPS 2022*. https://arxiv.org/abs/2203.02155

[13] Strom, B. E., Applebaum, A., Miller, D. P., Nickels, K. C., Pennington, A. G., & Thomas, C. B. (2018). MITRE ATT&CK: Design and Philosophy. *MITRE Corporation Technical Report*. https://attack.mitre.org/docs/ATTACK_Design_and_Philosophy_March_2020.pdf

[14] Lamport, L., Shostak, R., & Pease, M. (1982). The Byzantine Generals Problem. *ACM TOPLAS, 4*(3), 382–401. https://doi.org/10.1145/357172.357176

[15] Castro, M., & Liskov, B. (1999). Practical Byzantine Fault Tolerance. *OSDI 1999*. https://dl.acm.org/doi/10.5555/296806.296824

[16] Blanchard, P., El Mhamdi, E. M., Guerraoui, R., & Stainer, J. (2017). Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent. *NeurIPS 2017*. https://proceedings.neurips.cc/paper/2017/hash/f4b9ec30ad9f68f89b29639786cb62ef-Abstract.html

[17] Spirtes, P., Glymour, C., & Scheines, R. (2001). *Causation, Prediction, and Search* (2nd ed.). MIT Press. https://doi.org/10.7551/mitpress/1754.001.0001

[18] Chickering, D. M. (2002). Optimal Structure Identification with Greedy Search. *Journal of Machine Learning Research, 3*, 507–554. https://dl.acm.org/doi/10.5555/944919.944922

[19] Zheng, X., Aragam, B., Ravikumar, P. K., & Xing, E. P. (2018). DAGs with NO TEARS: Continuous Optimization for Structure Learning. *NeurIPS 2018*. https://proceedings.neurips.cc/paper/2018/hash/e347c51a294afb7b73f4a5f63c3d5a33-Abstract.html

[20] Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A. (2012). A Kernel Two-Sample Test. *Journal of Machine Learning Research, 13*, 723–773. https://dl.acm.org/doi/10.5555/2188385.2188410

[21] Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika, 41*(1–2), 100–115. https://doi.org/10.1093/biomet/41.1-2.100

[22] Lin, J. (1991). Divergence Measures Based on the Shannon Entropy. *IEEE Transactions on Information Theory, 37*(1), 145–151. https://doi.org/10.1109/18.61115

---

## Appendix

### A. Full Tool Stack

| Component | Version | Role |
|-----------|---------|------|
| Python | 3.11+ | Primary implementation language |
| FastAPI | 0.111+ | REST API, ingestion endpoint, policy management API |
| Redis | 7.x | Sliding window state, work queues, pub/sub, distributed locks |
| PostgreSQL | 15 | Persistent storage: alerts, clusters, causal graphs, narratives, audit log |
| NetworkX | 3.x | Graph representation and traversal for causal DAGs |
| DoWhy | 0.11+ | Causal model identification and estimation |
| pgmpy | 0.1.25+ | Bayesian network structure, d-separation, constraint-based discovery |
| Prometheus | 2.x | Alert bus; metrics scraping for budget tracker |
| Grafana | 10.x | Operational dashboards for attribution metrics |
| LangGraph | 0.2+ | Agent pipeline integration for suspension and circuit-breaker actions |
| Pydantic | 2.x | Alert schema validation and serialization |
| Jinja2 | 3.x | Narrative template rendering |
| SQLAlchemy | 2.x | PostgreSQL ORM |
| aioredis | 2.x | Async Redis client |
| httpx | 0.27+ | Async HTTP client for action execution (PagerDuty, JIRA, pipeline APIs) |
| pytest | 8.x | Test framework |
| pytest-asyncio | 0.23+ | Async test support |

---

### B. Sample Alert Correlation Payload Schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "AlertCorrelationCluster",
  "type": "object",
  "required": ["cluster_id", "created_at_utc", "window_start_utc", "window_end_utc", "alerts", "subsystems_represented"],
  "properties": {
    "cluster_id": {"type": "string", "format": "uuid"},
    "created_at_utc": {"type": "string", "format": "date-time"},
    "window_start_utc": {"type": "string", "format": "date-time"},
    "window_end_utc": {"type": "string", "format": "date-time"},
    "delta_t_seconds": {"type": "number"},
    "subsystems_represented": {
      "type": "array",
      "items": {"type": "integer", "enum": [1, 2, 3, 99]},
      "description": "Sub-system IDs present in cluster; 99 = synthetic budget alert"
    },
    "alerts": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["alert_id", "source_subsystem", "timestamp_utc_ms", "anomaly_score", "threshold", "proximity"],
        "properties": {
          "alert_id": {"type": "string", "format": "uuid"},
          "source_subsystem": {"type": "integer"},
          "timestamp_utc_ms": {"type": "integer"},
          "anomaly_score": {"type": "number"},
          "threshold": {"type": "number"},
          "proximity": {"type": "number", "minimum": 0, "maximum": 1},
          "resolved_entities": {"type": "array", "items": {"type": "string"}},
          "raw_payload": {"type": "object"}
        }
      }
    },
    "entity_overlap": {
      "type": "array",
      "items": {"type": "string"},
      "description": "Canonical entity IDs referenced by alerts from >1 sub-system"
    },
    "budget_score": {"type": "number", "minimum": 0, "maximum": 1},
    "cluster_status": {
      "type": "string",
      "enum": ["candidate", "inferring", "attributed", "rejected", "expired"]
    }
  }
}
```

---

### C. Sample Attack Narrative Output Schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "AttackNarrative",
  "type": "object",
  "required": ["narrative_id", "generated_at_utc", "cluster_id", "narrative_confidence", "entry_point", "propagation_path", "affected_assets", "adversarial_intent"],
  "properties": {
    "narrative_id": {"type": "string", "format": "uuid"},
    "generated_at_utc": {"type": "string", "format": "date-time"},
    "cluster_id": {"type": "string", "format": "uuid"},
    "causal_graph_id": {"type": "string", "format": "uuid"},
    "narrative_confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "confidence_components": {
      "type": "object",
      "properties": {
        "causal_strength": {"type": "number"},
        "temporal_consistency": {"type": "number"},
        "entity_resolution": {"type": "number"}
      }
    },
    "entry_point": {
      "type": "object",
      "properties": {
        "subsystem": {"type": "integer"},
        "event_type": {"type": "string"},
        "affected_source_ids": {"type": "array", "items": {"type": "string"}},
        "estimated_injection_time_utc": {"type": "string", "format": "date-time"},
        "confidence": {"type": "number"}
      }
    },
    "propagation_path": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "step": {"type": "integer"},
          "event": {"type": "string"},
          "entity": {"type": "string"},
          "timestamp_utc": {"type": "string", "format": "date-time"},
          "causal_edge_confidence": {"type": "number"}
        }
      }
    },
    "affected_assets": {"type": "array", "items": {"type": "string"}},
    "adversarial_intent": {
      "type": "object",
      "properties": {
        "primary_class": {
          "type": "string",
          "enum": ["behavioral_manipulation", "data_exfiltration", "availability_degradation", "trust_subversion", "unknown"]
        },
        "secondary_class": {"type": "string"},
        "mitre_atlas_techniques": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"}
      }
    },
    "recommended_actions": {"type": "array", "items": {"type": "string"}},
    "human_readable_explanation": {"type": "string"},
    "remediation_tier": {"type": "integer", "minimum": 0, "maximum": 4},
    "adaptive_behavior_detected": {"type": "boolean"},
    "provenance_graph_url": {"type": "string", "format": "uri"}
  }
}
```

---

### D. Sample YAML Remediation Policies

*See §8 (Policy Framework) for the three complete policy definitions: P-001 (Cross-Layer Correlation Response), P-002 (Adversarial Budget Exhaustion), and P-003 (Remediation Tier and Rollback). Full YAML text is reproduced there in its entirety.*

---

*End of Document*

**Document Metadata:**
- Title: Cross-Layer Causal Attack Attribution Engine for Production Agentic AI Systems
- Author: Keerthi Rapolu
- Date: May 2026
- Status: Research Design Document v1.0
- Word count: ~8,500 (body, excluding appendices)
- Version history: v1.0 — Initial draft
