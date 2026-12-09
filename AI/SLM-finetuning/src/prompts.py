from dataclasses import dataclass

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
NO_THINK_PREFIX = "<think>\n\n</think>\n\n"

QA_PASSES: tuple[tuple[str, str, str], ...] = (
    ("mechanisms", "Physical Mechanisms & Components", "How emissions occur, equipment operating principles, component anatomy, and process flow interactions."),
    ("equations", "Quantification Equations & Units", "Formulas, calculation steps, emission factors, conversion constants, variables, and physical units."),
    ("measurement", "Detection & Measurement Technologies", "Instruments (OGI, Hi-Flow, bagging, ultrasonic, FID), survey protocols, detection limits, and uncertainty."),
    ("mitigation", "Mitigation Controls & Regulatory Rules", "Abatement technologies, repair/replacement practices, numeric thresholds, and regulatory distinctions."),
    ("calculations", "Worked Calculations & Unit Conversions", "Step-by-step calculations, conversions (scf, m3/hr, kg/hr, tonnes/yr), and parameter sensitivity."),
    ("comparisons", "Method & Technology Comparisons", "Alternative quantification methods, tiers, detection instruments, accuracy, cost, and applicability trade-offs."),
    ("troubleshooting", "Failure Modes & Leak Diagnostics", "Equipment malfunction causes, abnormal venting/leakage symptoms, seal degradation, and diagnostic signs."),
    ("procedures", "Field Survey Workflows & Calibration", "Step-by-step field procedures, pre-survey checks, calibration, safety, and QA steps."),
    ("definitions", "Technical Terminology & Classifications", "Engineering definitions, acronyms, source-category boundaries, and equipment sub-types."),
    ("compliance", "Reporting Tiers & Audit Rules", "Reporting requirements, materiality cutoffs, documentation evidence, and survey intervals."),
    ("scenarios", "Applied Operational Scenarios", "Practical operator scenarios ('what applies when X occurs'), site selection criteria, and decision logic."),
    ("synthesis", "Cause-and-Effect & Uncertainty Drivers", "Why process variables drive emissions, measurement uncertainty sources, and estimation-level improvements."),
    ("edge_cases", "Boundary Conditions & Exceptions", "Boundary conditions, intermittent events, low-bleed vs. high-bleed thresholds, and startup/shutdown exceptions."),
    ("audit_verification", "Audit Evidence & QA/QC Checks", "Data validation checks, calibration logs, verification evidence, and reconciliation checks."),
    ("cross_tgd_mapping", "Cross-Equipment Source Mapping", "Mapping emission sources across equipment categories, upstream vs. midstream boundaries, and inventory roll-ups."),
)


def build_generator_prompt(angle_label: str, angle_focus: str, num_pairs: int = 10) -> str:
    categories = "|".join(item[0] for item in QA_PASSES)
    return (
        "You are an Oil & Gas Methane Engineering Subject Matter Expert.\n"
        f"PASS FOCUS - {angle_label}: {angle_focus}\n\n"
        "RULES:\n"
        f"1. Generate up to {num_pairs} self-contained QA pairs strictly supported by the excerpt.\n"
        "2. Never cite page numbers, sections, tables, figures, or document titles (write standalone domain knowledge).\n"
        "3. Never use phrases like 'according to the text' or 'in the document'.\n"
        "4. Copy numbers, equations, thresholds, and units accurately.\n"
        f'5. Output ONLY a valid JSON array: [{{"question": "...", "answer": "...", "category": "{categories}"}}]\n'
    )


@dataclass(frozen=True)
class ModelPersonas:
    slm_assistant: str = (
        "You are a specialized Oil & Gas Methane Emissions Technical Assistant trained on the "
        "Climate & Clean Air Coalition (CCAC) Oil & Gas Methane Partnership (OGMP) Technical Guidance Documents. "
        "Provide accurate, concise engineering answers including exact variable definitions, measurement units, "
        "and regulatory distinctions."
    )


PERSONAS = ModelPersonas()


def format_qwen_chat(question: str, answer: str | None = None, system_prompt: str | None = None, enable_thinking: bool = False) -> str:
    sys_text = (system_prompt or PERSONAS.slm_assistant).strip()
    prefix = "" if enable_thinking else NO_THINK_PREFIX
    base = f"{IM_START}system\n{sys_text}{IM_END}\n{IM_START}user\n{question.strip()}{IM_END}\n{IM_START}assistant\n{prefix}"
    return f"{base}{answer.strip()}{IM_END}\n" if answer is not None else base
