"""
Synthetic healthcare data generator for ClinicalPulse.
Produces patients, admissions, vitals, and discharge notes
with realistic readmission-correlated signals.
"""

import json
import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")

# ── DRG configuration ─────────────────────────────────────────────────────────

DRG_CONFIG = {
    "Heart Failure":          {"code": "291", "base_readmit": 0.28, "avg_los": 5.2, "std_los": 2.1},
    "COPD":                   {"code": "192", "base_readmit": 0.22, "avg_los": 4.8, "std_los": 1.8},
    "Pneumonia":              {"code": "194", "base_readmit": 0.17, "avg_los": 4.1, "std_los": 1.6},
    "Sepsis":                 {"code": "871", "base_readmit": 0.24, "avg_los": 6.5, "std_los": 3.0},
    "Acute MI":               {"code": "280", "base_readmit": 0.15, "avg_los": 3.8, "std_los": 1.4},
    "Stroke":                 {"code": "065", "base_readmit": 0.12, "avg_los": 5.5, "std_los": 2.5},
    "Hip/Knee Replacement":   {"code": "470", "base_readmit": 0.04, "avg_los": 2.8, "std_los": 1.0},
    "CKD/Renal Failure":      {"code": "682", "base_readmit": 0.20, "avg_los": 4.2, "std_los": 1.9},
    "Diabetes Complications": {"code": "637", "base_readmit": 0.16, "avg_los": 3.5, "std_los": 1.5},
    "GI Hemorrhage":          {"code": "377", "base_readmit": 0.13, "avg_los": 3.9, "std_los": 1.7},
}

COMORBIDITY_POOL = [
    "Hypertension", "Type 2 Diabetes", "Atrial Fibrillation",
    "Chronic Kidney Disease", "Obesity", "Anemia",
    "Depression/Anxiety", "Sleep Apnea", "Hypothyroidism",
    "Peripheral Vascular Disease",
]

DRG_COMORBIDITY_BIAS = {
    "Heart Failure":          ["Hypertension", "Atrial Fibrillation", "Chronic Kidney Disease"],
    "COPD":                   ["Sleep Apnea", "Depression/Anxiety", "Anemia"],
    "Sepsis":                 ["Type 2 Diabetes", "Chronic Kidney Disease"],
    "Diabetes Complications": ["Hypertension", "Peripheral Vascular Disease", "Obesity"],
    "CKD/Renal Failure":      ["Hypertension", "Type 2 Diabetes", "Anemia"],
    "Acute MI":               ["Hypertension", "Type 2 Diabetes", "Obesity"],
}

DISPOSITIONS = {
    "Home":           {"weight": 55, "readmit_mult": 1.00},
    "Home Health":    {"weight": 20, "readmit_mult": 1.30},
    "SNF":            {"weight": 15, "readmit_mult": 1.50},
    "AMA":            {"weight":  5, "readmit_mult": 2.00},
    "Rehab Facility": {"weight":  5, "readmit_mult": 1.20},
}

INSURANCES      = ["Medicare", "Medicaid", "Private", "Uninsured"]
INSURANCE_WGTS  = [45, 20, 30, 5]

# ── Helpers ───────────────────────────────────────────────────────────────────

def _sample_age() -> int:
    return int(np.clip(np.random.normal(67, 15), 18, 95))


def _sample_bmi() -> float:
    return round(float(np.random.normal(28.5, 5.5)), 1)


def _sample_comorbidities(age: int, drg_group: str) -> list:
    n = int(np.clip(np.random.poisson(2.5 + age // 20), 0, len(COMORBIDITY_POOL)))
    preferred = DRG_COMORBIDITY_BIAS.get(drg_group, [])
    selected = []
    pool = COMORBIDITY_POOL.copy()
    for c in preferred:
        if len(selected) < n and c in pool and random.random() < 0.70:
            selected.append(c)
            pool.remove(c)
    remainder_pool = [c for c in pool if c not in selected]
    extra = random.sample(remainder_pool, min(n - len(selected), len(remainder_pool)))
    return sorted(selected + extra)


def _charlson_score(comorbidities: list, age: int) -> int:
    score = sum([
        1 if "Type 2 Diabetes"           in comorbidities else 0,
        1 if "Chronic Kidney Disease"    in comorbidities else 0,
        1 if "Peripheral Vascular Disease" in comorbidities else 0,
        1 if "Atrial Fibrillation"       in comorbidities else 0,
    ])
    if age >= 50: score += 1
    if age >= 60: score += 1
    if age >= 70: score += 2
    return score


def _readmission_prob(drg: str, age: int, n_comorbid: int,
                      prior: int, disposition: str, los: int) -> float:
    base        = DRG_CONFIG[drg]["base_readmit"]
    age_mult    = 1.0 + max(0, age - 65) * 0.008
    comorbid_m  = 1.0 + n_comorbid * 0.05
    prior_m     = 1.0 + prior * 0.18
    disp_m      = DISPOSITIONS[disposition]["readmit_mult"]
    los_m       = 1.0 + max(0, los - 5) * 0.025
    return min(0.92, base * age_mult * comorbid_m * prior_m * disp_m * los_m)

# ── Generators ────────────────────────────────────────────────────────────────

def generate_patients(n: int = 2000) -> pd.DataFrame:
    rows = []
    for _ in range(n):
        pid    = f"P{fake.unique.random_number(digits=6, fix_len=True)}"
        age    = _sample_age()
        bmi    = _sample_bmi()
        h_cm   = float(np.random.normal(170, 10))
        w_kg   = bmi * (h_cm / 100) ** 2
        drg    = random.choice(list(DRG_CONFIG.keys()))
        comor  = _sample_comorbidities(age, drg)
        rows.append({
            "patient_id":        pid,
            "name":              fake.name(),
            "age":               age,
            "gender":            random.choice(["Male", "Female"]),
            "dob":               (datetime.now() - timedelta(days=age * 365)).strftime("%Y-%m-%d"),
            "bmi":               bmi,
            "weight_kg":         round(w_kg, 1),
            "height_cm":         round(h_cm, 1),
            "insurance":         random.choices(INSURANCES, weights=INSURANCE_WGTS)[0],
            "comorbidities":     json.dumps(comor),
            "num_comorbidities": len(comor),
            "charlson_index":    _charlson_score(comor, age),
            "primary_drg":       drg,
        })
    return pd.DataFrame(rows)


def generate_admissions(patients_df: pd.DataFrame) -> pd.DataFrame:
    start = datetime(2022, 1, 1)
    end   = datetime(2024, 12, 31)
    rows  = []

    for _, pt in patients_df.iterrows():
        n_adm      = random.randint(1, 4)
        pt_history = []
        comor      = json.loads(pt["comorbidities"])

        for i in range(n_adm):
            drg = pt["primary_drg"] if i == 0 else random.choices(
                list(DRG_CONFIG.keys()), weights=[3,2,2,1,2,1,1,2,2,1]
            )[0]
            cfg = DRG_CONFIG[drg]
            los = max(1, int(np.random.normal(cfg["avg_los"], cfg["std_los"])))

            if pt_history:
                last_dc  = datetime.strptime(pt_history[-1]["discharge_date"], "%Y-%m-%d")
                adm_date = last_dc + timedelta(days=random.randint(10, 180))
            else:
                span     = (end - start).days - los
                adm_date = start + timedelta(days=random.randint(0, max(0, span)))

            if adm_date + timedelta(days=los) > end:
                break

            dc_date  = adm_date + timedelta(days=los)
            prior_12 = sum(
                1 for a in pt_history
                if (adm_date - datetime.strptime(a["discharge_date"], "%Y-%m-%d")).days <= 365
            )
            disp = random.choices(
                list(DISPOSITIONS.keys()),
                weights=[v["weight"] for v in DISPOSITIONS.values()]
            )[0]
            prob      = _readmission_prob(drg, pt["age"], pt["num_comorbidities"], prior_12, disp, los)
            readmit   = int(np.random.binomial(1, prob))
            adm_id    = f"A{fake.unique.random_number(digits=8, fix_len=True)}"

            rec = {
                "admission_id":         adm_id,
                "patient_id":           pt["patient_id"],
                "admission_date":       adm_date.strftime("%Y-%m-%d"),
                "discharge_date":       dc_date.strftime("%Y-%m-%d"),
                "los_days":             los,
                "drg_group":            drg,
                "drg_code":             cfg["code"],
                "discharge_disposition":disp,
                "prior_admissions_12m": prior_12,
                "readmitted_30d":       readmit,
                "admission_year":       adm_date.year,
                "admission_month":      adm_date.month,
                "admission_quarter":    f"Q{(adm_date.month - 1) // 3 + 1}",
                "readmission_prob":     round(prob, 4),
            }
            pt_history.append(rec)
            rows.append(rec)

    return pd.DataFrame(rows)


def generate_vitals(admissions_df: pd.DataFrame, patients_df: pd.DataFrame) -> pd.DataFrame:
    pt_lookup = patients_df.set_index("patient_id").to_dict("index")
    rows = []
    for _, adm in admissions_df.iterrows():
        drg    = adm["drg_group"]
        severe = adm["readmitted_30d"] == 1
        rows.append({
            "admission_id":    adm["admission_id"],
            "patient_id":      adm["patient_id"],
            "systolic_bp":     round(float(np.clip(np.random.normal(140 if severe else 128, 20), 70, 220)), 1),
            "diastolic_bp":    round(float(np.clip(np.random.normal(84 if severe else 78, 12), 40, 140)), 1),
            "heart_rate":      int(np.clip(np.random.normal(94 if severe else 82, 15), 40, 180)),
            "respiratory_rate":int(np.clip(np.random.normal(22 if severe else 18, 4), 10, 40)),
            "temperature":     round(float(np.clip(np.random.normal(37.5 if drg == "Sepsis" else 37.0, 0.5), 35.5, 40.5)), 1),
            "o2_sat":          round(float(np.clip(np.random.normal(91 if drg in ["COPD","Pneumonia"] else 96, 3), 70, 100)), 1),
            "glucose":         round(float(np.clip(np.random.normal(185 if drg == "Diabetes Complications" else 130, 45), 50, 500)), 1),
            "creatinine":      round(float(np.clip(np.random.normal(2.2 if drg in ["CKD/Renal Failure","Sepsis"] else 1.1, 0.6), 0.4, 10.0)), 2),
            "bun":             round(float(np.clip(np.random.normal(38 if severe else 22, 12), 5, 120)), 1),
            "sodium":          round(float(np.clip(np.random.normal(136 if severe else 139, 4), 120, 155)), 1),
        })
    return pd.DataFrame(rows)


# ── Clinical Note Templates ────────────────────────────────────────────────────

def _compliance_block(compliance: str, drg: str) -> str:
    if compliance == "non-compliant":
        return (
            "Patient admits to inconsistent medication use over the past month due to cost concerns "
            "and difficulty with the medication schedule. Patient also reports poor dietary adherence "
            "and missed follow-up appointments. Social work consult placed given inadequate social support "
            "and financial barriers to medication access."
        )
    elif compliance == "partially compliant":
        return (
            "Patient reports occasional missed doses and some dietary indiscretions over the past two weeks. "
            "Denies intentional non-compliance. Reports difficulty with medication costs. Counseling provided."
        )
    else:
        return (
            "Patient has been compliant with prescribed medications and dietary restrictions. "
            "Demonstrates good understanding of disease management and self-monitoring strategies."
        )


def _risk_factors_block(compliance: str, disposition: str, prior: int) -> str:
    factors = []
    if compliance == "non-compliant":
        factors += ["Medication non-compliance", "Financial barriers to medication access", "Inadequate social support"]
    if compliance == "partially compliant":
        factors += ["Partial medication adherence", "Dietary non-compliance"]
    if disposition in ("AMA", "SNF"):
        factors.append(f"Discharge to {disposition} — requires close outpatient monitoring")
    if prior >= 2:
        factors.append(f"History of {prior} prior hospitalizations in past 12 months")
    if not factors:
        factors = ["No significant readmission risk factors identified at this time"]
    return "\n".join(f"- {f}" for f in factors)


def _generate_note(patient: dict, adm: dict, compliance: str) -> str:
    drg  = adm["drg_group"]
    disp = adm["discharge_disposition"]
    los  = adm["los_days"]
    prior = adm["prior_admissions_12m"]
    age  = patient["age"]
    gender = patient["gender"]
    comor = json.loads(patient["comorbidities"])
    comor_str = ", ".join(comor[:4]) if comor else "none documented"

    drg_chief = {
        "Heart Failure":          "Progressive shortness of breath, bilateral lower extremity edema, and weight gain.",
        "COPD":                   "Acute exacerbation of COPD with increased dyspnea, cough, and sputum production.",
        "Pneumonia":              "Productive cough, fever, and dyspnea consistent with community-acquired pneumonia.",
        "Sepsis":                 "Altered mental status, fever, tachycardia, and hypotension consistent with sepsis.",
        "Acute MI":               "Acute chest pain with radiation to left arm and diaphoresis.",
        "Stroke":                 "Sudden onset right-sided weakness and expressive aphasia.",
        "Hip/Knee Replacement":   "Elective total joint replacement following progressive osteoarthritis.",
        "CKD/Renal Failure":      "Acute-on-chronic kidney injury with oliguria and fluid overload.",
        "Diabetes Complications": "Hyperglycemic crisis with blood glucose >450 mg/dL and dehydration.",
        "GI Hemorrhage":          "Hematemesis and melena with hemodynamic instability requiring urgent intervention.",
    }

    drg_course = {
        "Heart Failure": (
            f"Patient admitted to telemetry. IV diuresis initiated with furosemide; diuresed approximately "
            f"{random.randint(3,8)} liters over {random.randint(2,4)} days. BNP trended down significantly. "
            f"Echocardiogram performed. Cardiology consulted. {_compliance_block(compliance, drg)}"
        ),
        "COPD": (
            f"Patient started on nebulized bronchodilators, IV methylprednisolone, and supplemental oxygen. "
            f"Respiratory therapy involved. Pulmonology consulted. SpO2 improved from admission nadir. "
            f"{_compliance_block(compliance, drg)}"
        ),
        "Pneumonia": (
            f"Patient started on IV ceftriaxone and azithromycin per CAP protocol. "
            f"Respiratory status improved over {los} days. Transitioned to oral antibiotics at discharge. "
            f"{_compliance_block(compliance, drg)}"
        ),
        "Sepsis": (
            f"Patient resuscitated with {random.randint(2,4)}L IV crystalloid. Broad-spectrum antibiotics initiated. "
            f"Blood cultures obtained. ICU monitoring for first {random.randint(1,3)} days. "
            f"Source identified and targeted. {_compliance_block(compliance, drg)}"
        ),
        "Acute MI": (
            f"Patient taken to cardiac catheterization lab. {'PCI performed with drug-eluting stent placement.' if random.random()>0.3 else 'Medical management initiated.'} "
            f"Started on DAPT, statin, and beta-blocker. Cardiac rehab referral placed. "
            f"{_compliance_block(compliance, drg)}"
        ),
        "Stroke": (
            f"Neurology consulted. {'tPA administered within thrombolytic window.' if random.random()>0.5 else 'Mechanical thrombectomy performed.'} "
            f"MRI brain confirmed diagnosis. Physical, occupational, and speech therapy initiated. "
            f"{_compliance_block(compliance, drg)}"
        ),
        "Hip/Knee Replacement": (
            f"Elective procedure performed without intraoperative complications. Physical therapy initiated POD 1. "
            f"Pain managed with multimodal regimen. DVT prophylaxis in place. "
            f"{_compliance_block(compliance, drg)}"
        ),
        "CKD/Renal Failure": (
            f"Nephrology consulted. IV fluids and diuresis managed carefully given baseline CKD. "
            f"Renal ultrasound performed. {'Dialysis initiated.' if random.random()>0.7 else 'Dialysis deferred; renal function partially recovered.'} "
            f"{_compliance_block(compliance, drg)}"
        ),
        "Diabetes Complications": (
            f"Insulin drip initiated; glucose controlled within target range within {random.randint(6,24)} hours. "
            f"Endocrinology consulted. Diabetes education provided. A1c obtained: {round(random.uniform(7.5,13.5),1)}%. "
            f"{_compliance_block(compliance, drg)}"
        ),
        "GI Hemorrhage": (
            f"GI consulted. Emergent EGD performed; {'varices banded' if random.random()>0.5 else 'peptic ulcer treated with epinephrine injection'}. "
            f"2 units pRBC transfused. PPI infusion started. Hemostasis achieved. "
            f"{_compliance_block(compliance, drg)}"
        ),
    }

    meds = [
        f"- {random.choice(['Metoprolol','Carvedilol','Atenolol'])} {random.choice([25,50,100])} mg daily",
        f"- {random.choice(['Lisinopril','Losartan','Amlodipine'])} {random.choice([5,10,20,40])} mg daily",
        f"- {random.choice(['Atorvastatin','Rosuvastatin'])} {random.choice([20,40,80])} mg at bedtime",
    ]
    if "Heart Failure" in drg or "Heart Failure" in comor:
        meds.append(f"- Furosemide {random.choice([40,80,120])} mg daily")
    if "Type 2 Diabetes" in comor or drg == "Diabetes Complications":
        meds.append(f"- {random.choice(['Metformin','Empagliflozin','Semaglutide'])} per endocrinology")
    if "Atrial Fibrillation" in comor:
        meds.append(f"- {random.choice(['Apixaban','Rivaroxaban'])} {random.choice([5,10,20])} mg BID")

    dc_condition = "Fair" if compliance == "non-compliant" else ("Good" if compliance == "compliant" else "Stable")

    note = f"""DISCHARGE SUMMARY
{"=" * 60}
Patient  : {patient['name']}  |  MRN: {patient['patient_id']}
DOB      : {patient['dob']}  |  Age: {age}  |  Gender: {gender}
Attending: {fake.name()}, MD  |  Unit: {drg.split('/')[0]} Service
Admission: {adm['admission_date']}  |  Discharge: {adm['discharge_date']}  |  LOS: {los} days
{"=" * 60}

PRIMARY DIAGNOSIS: {drg} (DRG {adm['drg_code']})

CHIEF COMPLAINT:
{drg_chief.get(drg, 'Acute medical illness requiring inpatient care.')}

PAST MEDICAL HISTORY:
{chr(10).join(f'- {c}' for c in comor) if comor else '- No significant PMH documented'}

SOCIAL HISTORY:
- Insurance: {patient['insurance']}
- Living situation: {random.choice(['Lives alone','Lives with spouse','Lives with family','Assisted living'])}
- Tobacco: {random.choice(['Never smoker','Former smoker (quit >5 years)','Active smoker — counseled on cessation'])}

HOSPITAL COURSE:
{drg_course.get(drg, f'Patient admitted and treated for {drg}. Responded appropriately to management.')}

DISCHARGE CONDITION: {dc_condition}
DISCHARGE DISPOSITION: {disp}

DISCHARGE MEDICATIONS:
{chr(10).join(meds)}

FOLLOW-UP INSTRUCTIONS:
- Primary care physician within {random.randint(5,14)} days
- Specialist follow-up within {random.randint(7,21)} days
- {'URGENT: Cardiology within 5 days given high-risk presentation' if compliance == 'non-compliant' else f'Routine follow-up as scheduled'}
- Daily weight monitoring; call clinic if weight increases >2 lbs/day

RISK FACTORS FOR READMISSION:
{_risk_factors_block(compliance, disp, prior)}

PRIOR HOSPITALIZATIONS (past 12 months): {prior}
"""
    return note.strip()


def generate_notes(admissions_df: pd.DataFrame, patients_df: pd.DataFrame) -> dict:
    pt_lookup = patients_df.set_index("patient_id").to_dict("index")
    notes = {}
    for _, adm in admissions_df.iterrows():
        pt   = {"patient_id": adm["patient_id"], **pt_lookup[adm["patient_id"]]}
        prob = adm["readmission_prob"]
        if prob > 0.35:
            compliance = "non-compliant"
        elif prob > 0.20:
            compliance = random.choices(["partially compliant", "non-compliant"], weights=[70, 30])[0]
        else:
            compliance = random.choices(["compliant", "partially compliant"], weights=[80, 20])[0]

        note_id = f"N_{adm['admission_id']}"
        notes[note_id] = {
            "note_id":      note_id,
            "admission_id": adm["admission_id"],
            "patient_id":   adm["patient_id"],
            "drg_group":    adm["drg_group"],
            "readmitted":   int(adm["readmitted_30d"]),
            "compliance":   compliance,
            "text":         _generate_note(pt, adm.to_dict(), compliance),
        }
    return notes


# ── Orchestrator ─────────────────────────────────────────────────────────────

def generate_and_save_all(n_patients: int = 2000, force: bool = False) -> dict:
    os.makedirs(RAW_DIR, exist_ok=True)

    patients_path   = os.path.join(RAW_DIR, "patients.csv")
    admissions_path = os.path.join(RAW_DIR, "admissions.csv")
    vitals_path     = os.path.join(RAW_DIR, "vitals.csv")
    notes_path      = os.path.join(RAW_DIR, "notes.json")

    if not force and all(os.path.exists(p) for p in [patients_path, admissions_path, vitals_path, notes_path]):
        return {
            "patients":   pd.read_csv(patients_path),
            "admissions": pd.read_csv(admissions_path),
            "vitals":     pd.read_csv(vitals_path),
            "notes":      json.load(open(notes_path)),
        }

    print(f"[DataGenerator] Generating {n_patients} patients...")
    patients   = generate_patients(n_patients)
    print("[DataGenerator] Generating admissions...")
    admissions = generate_admissions(patients)
    print("[DataGenerator] Generating vitals...")
    vitals     = generate_vitals(admissions, patients)
    print("[DataGenerator] Generating clinical notes...")
    notes      = generate_notes(admissions, patients)

    patients.to_csv(patients_path, index=False)
    admissions.to_csv(admissions_path, index=False)
    vitals.to_csv(vitals_path, index=False)
    with open(notes_path, "w") as f:
        json.dump(notes, f)

    print(f"[DataGenerator] Done. {len(patients)} patients, {len(admissions)} admissions, {len(notes)} notes.")
    return {"patients": patients, "admissions": admissions, "vitals": vitals, "notes": notes}


if __name__ == "__main__":
    generate_and_save_all()
