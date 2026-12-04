"""Pharmacological taxonomy for the 86 DrugBank interaction types.

Every type is annotated with:
  kind      PK (pharmacokinetic: what one drug does to the *level* of the other) or
            PD (pharmacodynamic: drugs act on the same/opposing physiological target)
  stage     ADME stage for PK (absorption, distribution, metabolism, excretion, exposure)
            or direction for PD (synergistic / antagonistic)
  system    organ system affected
  severity  major / moderate / minor - following the Lexicomp/Micromedex convention:
            major = life-threatening or permanent harm, moderate = needs therapy change /
            monitoring, minor = limited clinical effect
  monitor   what a clinician should monitor
Severity is a rule-based clinical prior for the *type*; actual severity also depends on
dose, patient factors and the specific drugs.
"""

# type id -> (kind, stage, system, severity, monitor)
T = {
    0: ("PD", "synergistic", "Dermatological", "moderate", "Sun exposure, skin reactions"),
    1: ("PD", "synergistic", "Nervous system", "moderate", "Dry mouth, urinary retention, confusion (elderly)"),
    2: ("PK", "absorption", "Exposure", "moderate", "Therapeutic response of the affected drug"),
    3: ("PK", "metabolism", "Exposure", "moderate", "Loss of efficacy; consider dose increase (enzyme induction)"),
    4: ("PD", "antagonistic", "Cardiovascular", "minor", "Blood pressure"),
    5: ("PD", "synergistic", "Haematological", "major", "INR / aPTT, signs of bleeding"),
    6: ("PD", "synergistic", "Sensory (ear)", "major", "Hearing, tinnitus, audiometry"),
    7: ("PD", "synergistic", "Therapeutic", "minor", "Clinical response (often intended combination)"),
    8: ("PD", "synergistic", "Endocrine/metabolic", "major", "Blood glucose, hypoglycaemia symptoms"),
    9: ("PD", "synergistic", "Cardiovascular", "moderate", "Blood pressure, dizziness"),
    10: ("PK", "metabolism", "Exposure", "moderate", "Efficacy of prodrug (reduced activation)"),
    11: ("PD", "antagonistic", "Haematological", "major", "INR, thrombosis risk"),
    12: ("PK", "absorption", "Exposure", "minor", "Separate administration times"),
    13: ("PD", "antagonistic", "Respiratory", "moderate", "Bronchospasm, peak flow"),
    14: ("PD", "synergistic", "Cardiovascular", "major", "ECG, cardiac function"),
    15: ("PD", "synergistic", "Nervous system", "major", "Sedation, respiratory rate, falls"),
    16: ("PD", "antagonistic", "Musculoskeletal", "moderate", "Neuromuscular blockade depth"),
    17: ("PK", "absorption", "Exposure", "moderate", "Adverse effects of the affected drug"),
    18: ("PD", "synergistic", "Cardiovascular", "moderate", "Blood pressure, peripheral ischaemia"),
    19: ("PD", "synergistic", "Cardiovascular", "major", "ECG (QTc), electrolytes (K, Mg)"),
    20: ("PD", "synergistic", "Musculoskeletal", "major", "Prolonged paralysis, respiratory function"),
    21: ("PD", "synergistic", "Musculoskeletal", "moderate", "Muscle weakness"),
    22: ("PD", "synergistic", "Nervous system", "moderate", "Heart rate, blood pressure, insomnia"),
    23: ("PD", "synergistic", "Endocrine/metabolic", "moderate", "Serum calcium"),
    24: ("PD", "synergistic", "Cardiovascular", "major", "ECG (PR interval), heart rate"),
    25: ("PD", "antagonistic", "Haematological", "major", "Thrombotic events"),
    26: ("PD", "synergistic", "Nervous system", "major", "Seizure threshold"),
    27: ("PD", "synergistic", "Dermatological", "minor", "Skin reactions"),
    28: ("PD", "antagonistic", "Renal", "moderate", "Fluid balance, weight, oedema"),
    29: ("PD", "synergistic", "Cardiovascular", "moderate", "Postural blood pressure, falls"),
    30: ("PD", "synergistic", "Cardiovascular", "major", "Blood pressure"),
    31: ("PD", "synergistic", "Nervous system", "moderate", "Drowsiness, driving"),
    32: ("PD", "synergistic", "Cardiovascular", "major", "ECG (QTc), electrolytes"),
    33: ("PD", "synergistic", "Immune", "major", "Infection, blood counts"),
    34: ("PD", "synergistic", "Nervous system", "major", "Neurological status"),
    35: ("PD", "synergistic", "Nervous system", "moderate", "Extrapyramidal symptoms, sedation"),
    36: ("PD", "antagonistic", "Cardiovascular", "moderate", "Blood pressure control"),
    37: ("PD", "synergistic", "Cardiovascular", "moderate", "Hypotension, headache"),
    38: ("PD", "synergistic", "Gastrointestinal", "minor", "Bowel habit"),
    39: ("PD", "synergistic", "Respiratory", "major", "Respiratory rate, oxygen saturation"),
    40: ("PD", "synergistic", "Nervous system", "major", "Blood pressure, sedation"),
    41: ("PD", "synergistic", "Renal/electrolyte", "major", "Serum potassium, ECG"),
    42: ("PK", "distribution", "Exposure", "minor", "Free drug level (highly protein-bound drugs)"),
    43: ("PD", "synergistic", "Nervous system", "major", "Neurological status"),
    44: ("PD", "antagonistic", "Diagnostic", "minor", "Interpretation of diagnostic test"),
    45: ("PD", "synergistic", "Respiratory", "major", "Bronchospasm"),
    46: ("PK", "metabolism", "Exposure", "moderate", "Toxicity of affected drug (enzyme inhibition)"),
    47: ("PD", "synergistic", "Musculoskeletal", "major", "Muscle pain, CK levels, urine colour"),
    48: ("PD", "synergistic", "General", "moderate", "General adverse effects"),
    49: ("PD", "synergistic", "Cardiovascular", "major", "Oedema, breathlessness, weight"),
    50: ("PD", "synergistic", "Endocrine/metabolic", "moderate", "Serum calcium"),
    51: ("PD", "antagonistic", "Nervous system", "moderate", "Pain control"),
    52: ("PD", "synergistic", "Haematological", "major", "Bleeding"),
    53: ("PD", "synergistic", "Cardiovascular", "moderate", "Heart rate"),
    54: ("PD", "synergistic", "Renal/electrolyte", "moderate", "Serum sodium, confusion"),
    55: ("PD", "synergistic", "Cardiovascular", "moderate", "Blood pressure"),
    56: ("PD", "synergistic", "Renal", "major", "Serum creatinine, urine output"),
    57: ("PD", "antagonistic", "Cardiovascular", "minor", "Cardiac function"),
    58: ("PD", "synergistic", "Gastrointestinal", "moderate", "GI bleeding, dyspepsia"),
    59: ("PD", "synergistic", "Cardiovascular", "moderate", "Blood pressure, dizziness"),
    60: ("PD", "antagonistic", "Nervous system", "minor", "Clinical response"),
    61: ("PK", "absorption", "Exposure", "moderate", "Adverse effects of affected drug"),
    62: ("PD", "synergistic", "Haematological", "major", "Full blood count"),
    63: ("PD", "synergistic", "Nervous system", "major", "Serotonin syndrome (agitation, clonus, hyperthermia)"),
    64: ("PK", "excretion", "Exposure", "moderate", "Efficacy of affected drug"),
    65: ("PD", "synergistic", "Haematological", "major", "Signs of bleeding, haemoglobin"),
    66: ("PK", "absorption", "Exposure", "moderate", "Efficacy; separate dosing times"),
    67: ("PD", "synergistic", "Renal/electrolyte", "major", "Serum potassium, ECG"),
    68: ("PD", "synergistic", "Nervous system", "minor", "Pain control, sedation"),
    69: ("PD", "antagonistic", "Therapeutic", "moderate", "Efficacy of affected drug"),
    70: ("PD", "synergistic", "Cardiovascular", "moderate", "Blood pressure"),
    71: ("PK", "excretion", "Exposure", "moderate", "Toxicity / serum levels of affected drug"),
    72: ("PK", "exposure", "Exposure", "moderate", "Toxicity / serum levels of affected drug"),
    73: ("PD", "synergistic", "Cardiovascular", "moderate", "Oedema, weight"),
    74: ("PK", "exposure", "Exposure", "moderate", "Efficacy of affected drug"),
    75: ("PD", "antagonistic", "Nervous system", "minor", "Sedation level"),
    76: ("PK", "metabolism", "Exposure", "moderate", "Toxicity of active metabolite"),
    77: ("PD", "synergistic", "Endocrine/metabolic", "moderate", "Blood glucose"),
    78: ("PD", "synergistic", "Nervous system", "major", "Sedation and blood pressure"),
    79: ("PD", "synergistic", "Hepatic", "major", "Liver function tests (ALT/AST, bilirubin)"),
    80: ("PD", "synergistic", "Haematological", "major", "Thrombosis (DVT/PE symptoms)"),
    81: ("PD", "synergistic", "Cardiovascular", "major", "ECG, palpitations"),
    82: ("PD", "synergistic", "Renal/electrolyte", "moderate", "Serum potassium"),
    83: ("PD", "synergistic", "Cardiovascular", "moderate", "Blood pressure"),
    84: ("PD", "synergistic", "Cardiovascular", "moderate", "Heart rate"),
    85: ("PD", "synergistic", "Immune", "major", "Allergic reactions"),
}

KIND_TEXT = {
    "PK": "Pharmacokinetic - one drug changes the absorption, distribution, metabolism or excretion "
          "(and therefore blood level) of the other.",
    "PD": "Pharmacodynamic - both drugs act on the same physiological system, adding to (synergistic) "
          "or opposing (antagonistic) each other's effects.",
}


def describe(type_id: int) -> dict:
    kind, stage, system, severity, monitor = T[type_id]
    return {"kind": kind, "kind_text": KIND_TEXT[kind], "stage": stage, "system": system,
            "severity": severity, "monitor": monitor}
