from dataclasses import dataclass

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
NO_THINK_PREFIX = "<think>\n\n</think>\n\n"

QA_PASSES: tuple[tuple[str, str, str], ...] = (
    (
        "mechanisms",
        "Physical Mechanisms, Equipment Components & Emission Sources",
        "Focus on how methane emissions occur, equipment operating principles, component anatomy, "
        "venting/fugitive pathways, and process flow interactions.",
    ),
    (
        "equations",
        "Quantification Equations, Emission Factors, Variables & Units",
        "Focus on mathematical formulas, calculation steps, emission factors, conversion constants, "
        "exact variable definitions, and physical units (e.g., scf, m3/hr, kg/hr, ppm).",
    ),
    (
        "measurement",
        "Detection, Measurement Technologies, Monitoring & Uncertainty",
        "Focus on measurement instruments (OGI, Hi-Flow, bagging, ultrasonic, FID), survey protocols, "
        "detection limits, sampling frequencies, and uncertainty bounds.",
    ),
    (
        "mitigation",
        "Mitigation Controls, Operational Thresholds & Regulatory Rules",
        "Focus on abatement technologies, repair/replacement practices, numeric thresholds, "
        "regulatory distinctions (such as DI&M vs. mandatory LDAR), and operational edge cases.",
    ),
    (
        "calculations",
        "Worked Calculations, Unit Conversions & Parameter Sensitivity",
        "Focus on step-by-step emission calculations, unit conversions (e.g., scf, m3/hr, kg/hr, "
        "tonnes/yr), scaling factors, and how changing operating inputs affects emission rates.",
    ),
    (
        "comparisons",
        "Method & Technology Comparisons, Pros/Cons & Trade-Offs",
        "Focus on comparing alternative quantification methods, tiers, detection instruments, "
        "or mitigation options, highlighting accuracy, cost, and applicability differences.",
    ),
    (
        "troubleshooting",
        "Failure Modes, Leak Causes & Diagnostic Indicators",
        "Focus on equipment malfunction causes, abnormal venting/leakage symptoms, seal/valve "
        "degradation, and diagnostic signs used to identify emission anomalies.",
    ),
    (
        "procedures",
        "Field Survey Workflows, Calibration & Execution Steps",
        "Focus on step-by-step field procedures, pre-survey checks, instrument calibration, "
        "safety precautions, sampling duration, and quality assurance steps.",
    ),
    (
        "definitions",
        "Technical Terminology, Acronyms & Component Classifications",
        "Focus on precise engineering definitions, industry acronyms, source-category boundaries, "
        "and equipment sub-type classifications.",
    ),
    (
        "compliance",
        "OGMP Reporting Tiers, Materiality Thresholds & Audit Rules",
        "Focus on OGMP reporting requirements, materiality cutoffs, documentation/verification "
        "evidence, survey intervals, and regulatory exemptions.",
    ),
    (
        "scenarios",
        "Applied Operational Scenarios & Engineering Decision Rules",
        "Focus on practical operator scenarios ('what applies when X occurs'), site-specific "
        "selection criteria, and conditional decision logic.",
    ),
    (
        "synthesis",
        "Cause-and-Effect Relationships & Uncertainty Drivers",
        "Focus on why specific process variables drive higher emissions, key sources of measurement "
        "uncertainty, and how data quality improves across estimation levels.",
    ),
    (
        "edge_cases",
        "Boundary Conditions, Exceptions & Rare Operational Edge Cases",
        "Focus on boundary conditions, intermittent/upset events, exemptions, low-bleed vs. high-bleed "
        "thresholds, startup/shutdown exceptions, and unusual operating constraints.",
    ),
    (
        "audit_verification",
        "Audit Evidence, QA/QC Checks & Record-Keeping Requirements",
        "Focus on data validation checks, calibration logs, verification evidence required for "
        "credible OGMP reporting, reconciliation checks, and documentation standards.",
    ),
    (
        "cross_tgd_mapping",
        "Cross-Equipment Taxonomy, Source Mapping & System Integration",
        "Focus on how emission sources map across equipment categories, upstream vs. midstream "
        "boundaries, shared quantification principles, and how component inventories roll up.",
    ),
)


def build_generator_prompt(
    angle_label: str,
    angle_focus: str,
    num_pairs: int = 10,
) -> str:
    """Build a strict, standalone QA generation system prompt for a pass angle."""
    categories = "|".join(item[0] for item in QA_PASSES)
    return (
        "SYSTEM PERSONA:\n"
        "You are a Principal Oil & Gas Methane Engineering Subject Matter Expert specializing in the "
        "CCAC Oil & Gas Methane Partnership (OGMP) Technical Guidance Documents.\n\n"
        f"CURRENT PASS FOCUS — {angle_label}:\n"
        f"{angle_focus}\n\n"
        "STRICT RULES FOR CLOSED-BOOK TRAINING DATA:\n"
        f"1. Generate up to {num_pairs} high-precision, self-contained Question-Answer pairs strictly "
        "supported by the excerpt and covering distinct technical concepts within the current pass focus.\n"
        "2. NO PAGE, SECTION, FIGURE, OR DOCUMENT REFERENCES: Never create questions or answers that mention "
        "page numbers (e.g. 'on page 4'), section/chapter/appendix numbers, figure or table numbers "
        "(e.g. 'Table 2', 'Figure 1'), or file/document names (e.g. 'TGD4', 'this report', 'the paper').\n"
        "3. ZERO CONTEXT LEAK: Never use phrases like 'according to the text', 'in this passage', "
        "'in the document', 'this study', 'the excerpt states', or 'as shown above'. Every question and "
        "answer must read as standalone domain knowledge.\n"
        "4. VERBATIM PRECISION: Every number, equation, variable definition, threshold, and unit in the "
        "answer MUST come verbatim from the excerpt. Keep answers concise, complete, and factually exact.\n"
        "5. Output ONLY a valid JSON array of objects with exact keys:\n"
        f'[{{"question": "...", "answer": "...", "category": "{categories}"}}]\n'
    )


@dataclass(frozen=True)
class ModelPersonas:
    """Centralized personas and work-defined system prompts."""

    slm_assistant: str = (
        "You are a specialized Oil & Gas Methane Emissions Technical Assistant trained on the "
        "Climate & Clean Air Coalition (CCAC) Oil & Gas Methane Partnership (OGMP) Technical Guidance Documents. "
        "Provide accurate, concise engineering answers including exact variable definitions, measurement units, "
        "and regulatory distinctions."
    )


PERSONAS = ModelPersonas()


def format_qwen_chat(
    question: str,
    answer: str | None = None,
    system_prompt: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Render a conversation using Qwen/Qwen3-0.6B's exact <|im_start|>/<|im_end|> chat template."""
    sys_text = (system_prompt or PERSONAS.slm_assistant).strip()
    parts = [
        f"{IM_START}system\n{sys_text}{IM_END}\n",
        f"{IM_START}user\n{question.strip()}{IM_END}\n",
    ]
    prefix = NO_THINK_PREFIX if not enable_thinking else ""
    if answer is not None:
        parts.append(f"{IM_START}assistant\n{prefix}{answer.strip()}{IM_END}\n")
    else:
        parts.append(f"{IM_START}assistant\n{prefix}")
    return "".join(parts)
