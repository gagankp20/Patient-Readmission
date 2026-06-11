"""
Real data loader for ClinicalPulse.

Sources:
  1. Kaggle — UCI Diabetes 130-US Hospitals dataset (100k real patient encounters)
     https://www.kaggle.com/datasets/brandao/diabetes
  2. MTSamples.com — Real de-identified medical transcription notes (scraped)
     Used as the unstructured corpus for the RAG pipeline.

Run once; all data is cached to data/raw/ on disk.
"""

import json
import os
import random
import time
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")

KAGGLE_DATASET = "brandao/diabetes"
SAMPLE_CSV     = "diabetic_data.csv"

# ── Lookup tables ─────────────────────────────────────────────────────────────

AGE_MAP = {
    "[0-10)": 5,  "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
    "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
    "[80-90)": 85, "[90-100)": 95,
}

DISPOSITION_MAP = {
    1: "Home",          2: "Home Health",    3: "SNF",
    4: "Home Health",   5: "Home Health",    6: "Home Health",
    7: "Home Health",   8: "Home Health",    9: "Home Health",
    10: "Home Health",  11: "Home",          12: "Home",
    13: "SNF",          14: "Home Health",   15: "Rehab Facility",
    16: "Rehab Facility", 17: "Rehab Facility", 18: "Home",
    19: "Home",         20: "Home Health",   22: "Rehab Facility",
    23: "Rehab Facility", 24: "Rehab Facility", 25: "Home Health",
    26: "AMA",          27: "AMA",           28: "Rehab Facility",
    29: "Home Health",  30: "Home Health",
}

PAYER_MAP = {
    "MC": "Medicare",  "MD": "Medicaid",   "BC": "Private",
    "HM": "Private",   "CM": "Private",    "OG": "Private",
    "PO": "Private",   "SI": "Private",    "WC": "Private",
    "CH": "Private",   "DM": "Medicare",   "UN": "Uninsured",
    "SP": "Uninsured", "?":  "Unknown",
}

MEDICATION_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]

# MTSamples category URLs
MTSAMPLES_CATEGORIES = {
    "Discharge Summary": "https://mtsamples.com/site/pages/sitemap.asp?stype=10",
    "Cardiology":        "https://mtsamples.com/site/pages/sitemap.asp?stype=4",
    "Pulmonary":         "https://mtsamples.com/site/pages/sitemap.asp?stype=21",
    "Nephrology":        "https://mtsamples.com/site/pages/sitemap.asp?stype=17",
    "Endocrinology":     "https://mtsamples.com/site/pages/sitemap.asp?stype=9",
    "General Medicine":  "https://mtsamples.com/site/pages/sitemap.asp?stype=11",
}

DRG_TO_MTSAMPLES = {
    "Heart Failure":          ["Cardiology", "Discharge Summary"],
    "COPD":                   ["Pulmonary", "Discharge Summary"],
    "Pneumonia":              ["Pulmonary", "Discharge Summary"],
    "Sepsis":                 ["General Medicine", "Discharge Summary"],
    "Acute MI":               ["Cardiology", "Discharge Summary"],
    "Stroke":                 ["General Medicine", "Discharge Summary"],
    "Hip/Knee Replacement":   ["General Medicine", "Discharge Summary"],
    "CKD/Renal Failure":      ["Nephrology", "Discharge Summary"],
    "Diabetes Complications": ["Endocrinology", "Discharge Summary"],
    "GI Hemorrhage":          ["General Medicine", "Discharge Summary"],
    "Other":                  ["Discharge Summary", "General Medicine"],
}

# ── ICD-9 → DRG mapping ───────────────────────────────────────────────────────

def _icd9_to_drg(code: str) -> str:
    if pd.isna(code) or str(code).strip() in ["?", "", "nan"]:
        return "Other"
    code = str(code).strip().upper()
    if code.startswith(("V", "E")):
        return "Other"
    try:
        prefix = int(float(code[:3]))
    except (ValueError, IndexError):
        return "Other"
    if prefix == 428:               return "Heart Failure"
    if prefix in [491, 492, 496]:   return "COPD"
    if 480 <= prefix <= 487:        return "Pneumonia"
    if prefix in [38, 995]:         return "Sepsis"
    if prefix == 410:               return "Acute MI"
    if 433 <= prefix <= 436:        return "Stroke"
    if prefix in [820, 821, 715]:   return "Hip/Knee Replacement"
    if prefix in [584, 585, 586, 403]: return "CKD/Renal Failure"
    if prefix == 250:               return "Diabetes Complications"
    if prefix in [531, 532, 533, 534, 578]: return "GI Hemorrhage"
    return "Other"


def _charlson_from_icd9(diag1: str, diag2: str, diag3: str, age: int) -> int:
    codes = [str(d).strip() for d in [diag1, diag2, diag3] if not pd.isna(d) and str(d).strip() not in ["?", ""]]
    score = 0
    for c in codes:
        try:
            n = int(float(c[:3]))
            if n == 250:               score += 1   # Diabetes
            if n in [585, 586, 403]:   score += 2   # CKD
            if n in [440, 441, 443]:   score += 1   # Vascular disease
            if n == 428:               score += 1   # Heart failure
            if n in [491, 492, 496]:   score += 1   # COPD
            if n in [433, 434, 435, 436]: score += 1  # Stroke
        except (ValueError, IndexError):
            pass
    if age >= 50: score += 1
    if age >= 60: score += 1
    if age >= 70: score += 2
    return score


# ── Kaggle download ───────────────────────────────────────────────────────────

def download_kaggle_dataset() -> str:
    """Download the Kaggle diabetes dataset. Returns path to CSV."""
    csv_path = os.path.join(RAW_DIR, SAMPLE_CSV)
    if os.path.exists(csv_path):
        print(f"[DataLoader] Kaggle CSV already exists: {csv_path}")
        return csv_path

    os.makedirs(RAW_DIR, exist_ok=True)
    zip_path = os.path.join(RAW_DIR, "diabetes.zip")

    # Try kaggle CLI
    try:
        import subprocess
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
             "-p", RAW_DIR, "--unzip"],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode == 0 and os.path.exists(csv_path):
            print("[DataLoader] Kaggle dataset downloaded via CLI.")
            return csv_path
        print(f"[DataLoader] Kaggle CLI output: {result.stderr}")
    except Exception as e:
        print(f"[DataLoader] Kaggle CLI failed: {e}")

    raise FileNotFoundError(
        "\n\n" + "=" * 60 +
        "\nKaggle dataset not found. Please download it manually:\n\n"
        "  1. Go to: https://www.kaggle.com/datasets/brandao/diabetes\n"
        "  2. Click 'Download' (requires free Kaggle account)\n"
        "  3. Extract diabetic_data.csv\n"
        f"  4. Place it at: {csv_path}\n\n"
        "OR set up Kaggle API:\n"
        "  1. kaggle.com → Account → Create API Token → download kaggle.json\n"
        "  2. Place kaggle.json at: C:\\Users\\<you>\\.kaggle\\kaggle.json\n"
        "  3. pip install kaggle\n"
        "  4. Restart the app\n" +
        "=" * 60
    )


# ── Kaggle data processing ────────────────────────────────────────────────────

def _assign_synthetic_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Kaggle data has no real dates. Assign synthetic ordered dates
    so trend charts and temporal features work correctly.
    """
    df = df.sort_values(["patient_nbr", "encounter_id"]).copy()
    start = datetime(2022, 1, 1)
    adm_dates, dc_dates = [], []

    prev_pid, prev_dc = None, None
    for _, row in df.iterrows():
        if row["patient_nbr"] != prev_pid:
            adm_date = start + timedelta(days=random.randint(0, 365))
        else:
            adm_date = prev_dc + timedelta(days=random.randint(30, 180))
        dc_date = adm_date + timedelta(days=int(row["time_in_hospital"]))
        adm_dates.append(adm_date)
        dc_dates.append(dc_date)
        prev_pid = row["patient_nbr"]
        prev_dc  = dc_date

    df["admission_date"]  = [d.strftime("%Y-%m-%d") for d in adm_dates]
    df["discharge_date"]  = [d.strftime("%Y-%m-%d") for d in dc_dates]
    df["admission_year"]  = [d.year  for d in adm_dates]
    df["admission_month"] = [d.month for d in adm_dates]
    df["admission_quarter"] = [f"Q{(d.month-1)//3+1}" for d in adm_dates]
    return df


def load_kaggle_data(sample_size: int = None) -> dict:
    """Load, clean and structure the Kaggle diabetes dataset."""
    csv_path = download_kaggle_dataset()
    print(f"[DataLoader] Reading {csv_path}...")
    raw = pd.read_csv(csv_path, na_values=["?", "None", "nan"])

    if sample_size:
        raw = raw.sample(min(sample_size, len(raw)), random_state=42).copy()

    print(f"[DataLoader] Processing {len(raw):,} encounters...")

    # ── Core mappings ──────────────────────────────────────────────────────────
    raw["age_num"]      = raw["age"].map(AGE_MAP).fillna(60).astype(int)
    raw["disposition"]  = raw["discharge_disposition_id"].map(DISPOSITION_MAP).fillna("Home")
    raw["insurance"]    = raw["payer_code"].map(PAYER_MAP).fillna("Unknown")
    raw["drg_group"]    = raw["diag_1"].apply(_icd9_to_drg)
    raw["readmitted_30d"] = (raw["readmitted"] == "<30").astype(int)
    raw["gender_clean"] = raw["gender"].str.strip().replace({"Unknown/Invalid": "Unknown"})

    # Medications changed count
    med_cols_present = [c for c in MEDICATION_COLS if c in raw.columns]
    raw["num_meds_changed"] = (
        raw[med_cols_present]
        .isin(["Up", "Down", "Ch"])
        .sum(axis=1)
    )
    raw["on_insulin"] = (raw["insulin"].isin(["Up", "Down", "Steady", "Ch"])).astype(int) \
        if "insulin" in raw.columns else 0

    # Remove deaths (discharge_disposition == 11/19) — they can't readmit
    raw = raw[~raw["discharge_disposition_id"].isin([11, 19, 20, 21])].copy()

    # ── Assign synthetic dates ──────────────────────────────────────────────────
    raw = _assign_synthetic_dates(raw)

    # ── Build patients_df (unique patients) ────────────────────────────────────
    first_encounter = raw.sort_values("encounter_id").groupby("patient_nbr").first().reset_index()
    patients_df = pd.DataFrame({
        "patient_id":        first_encounter["patient_nbr"].astype(str).apply(lambda x: f"P{x}"),
        "age":               first_encounter["age_num"],
        "gender":            first_encounter["gender_clean"].fillna("Unknown"),
        "race":              first_encounter["race"].fillna("Unknown"),
        "insurance":         first_encounter["insurance"],
        "num_comorbidities": first_encounter["number_diagnoses"].fillna(1).astype(int),
        "charlson_index":    first_encounter.apply(
            lambda r: _charlson_from_icd9(r["diag_1"], r["diag_2"], r["diag_3"], r["age_num"]), axis=1
        ),
        "primary_drg":       first_encounter["drg_group"],
        "bmi":               np.nan,
    })

    pid_map = dict(zip(
        first_encounter["patient_nbr"].astype(str),
        patients_df["patient_id"]
    ))

    # ── Build admissions_df ────────────────────────────────────────────────────
    admissions_df = pd.DataFrame({
        "admission_id":          raw["encounter_id"].astype(str).apply(lambda x: f"A{x}"),
        "patient_id":            raw["patient_nbr"].astype(str).map(pid_map),
        "admission_date":        raw["admission_date"],
        "discharge_date":        raw["discharge_date"],
        "los_days":              raw["time_in_hospital"],
        "drg_group":             raw["drg_group"],
        "drg_code":              raw["diag_1"].fillna("250").astype(str).str[:3],
        "discharge_disposition": raw["disposition"],
        "prior_admissions_12m":  raw["number_inpatient"].fillna(0).astype(int),
        "readmitted_30d":        raw["readmitted_30d"],
        "admission_year":        raw["admission_year"],
        "admission_month":       raw["admission_month"],
        "admission_quarter":     raw["admission_quarter"],
        "readmission_prob":      np.nan,   # filled by model later
    })

    # ── Build labs_df (replaces vitals) ────────────────────────────────────────
    labs_df = pd.DataFrame({
        "admission_id":       raw["encounter_id"].astype(str).apply(lambda x: f"A{x}"),
        "patient_id":         raw["patient_nbr"].astype(str).map(pid_map),
        "num_lab_procedures": raw["num_lab_procedures"].fillna(0).astype(int),
        "num_procedures":     raw["num_procedures"].fillna(0).astype(int),
        "num_medications":    raw["num_medications"].fillna(0).astype(int),
        "number_diagnoses":   raw["number_diagnoses"].fillna(1).astype(int),
        "number_inpatient":   raw["number_inpatient"].fillna(0).astype(int),
        "number_emergency":   raw["number_emergency"].fillna(0).astype(int),
        "number_outpatient":  raw["number_outpatient"].fillna(0).astype(int),
        "num_meds_changed":   raw["num_meds_changed"].fillna(0).astype(int),
        "on_insulin":         raw["on_insulin"].fillna(0).astype(int),
        "A1c_cat":            raw["A1Cresult"].fillna("None") if "A1Cresult" in raw.columns else "None",
        "glucose_serum_cat":  raw["max_glu_serum"].fillna("None") if "max_glu_serum" in raw.columns else "None",
        "med_change_flag":    raw["change"].fillna("No") if "change" in raw.columns else "No",
        "on_diabetes_med":    (raw["diabetesMed"] == "Yes").astype(int) if "diabetesMed" in raw.columns else 0,
    })

    print(f"[DataLoader] Built: {len(patients_df):,} patients | {len(admissions_df):,} admissions")
    return {"patients": patients_df, "admissions": admissions_df, "labs": labs_df}


# ── MTSamples scraper ─────────────────────────────────────────────────────────

def _fetch_page(url: str, retries: int = 3) -> str | None:
    headers = {"User-Agent": "Mozilla/5.0 (research/education use)"}
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200:
                return r.text
        except requests.RequestException:
            pass
        time.sleep(1.5 * (attempt + 1))
    return None


def _parse_sample_links(html: str) -> list:
    """Extract individual sample URLs from a category listing page."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "sample.asp" in href:
            if href.startswith("http"):
                links.append(href)
            else:
                links.append("https://mtsamples.com" + href.lstrip("."))
    return list(set(links))


def _parse_sample_text(html: str) -> str | None:
    """Extract the transcription body from a sample page."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")

    # Try the main content area
    for selector in ["div#tran_box", "div.tran_box", "span#mt_sample", "div.entry-content"]:
        el = soup.select_one(selector)
        if el and len(el.get_text(strip=True)) > 100:
            return el.get_text(separator="\n").strip()

    # Fallback: largest text block
    candidates = [p.get_text(separator="\n").strip()
                  for p in soup.find_all(["p", "div"])
                  if len(p.get_text(strip=True)) > 200]
    return max(candidates, key=len) if candidates else None


def scrape_mtsamples(max_per_category: int = 12) -> dict:
    """
    Scrape real de-identified clinical notes from MTSamples.com.
    Returns dict: {note_id: {text, category, url}}
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        print("[MTSamples] beautifulsoup4 not installed — pip install beautifulsoup4")
        return {}

    notes_raw = {}
    print("[MTSamples] Scraping clinical notes...")

    for category, cat_url in MTSAMPLES_CATEGORIES.items():
        print(f"  → {category}...")
        html = _fetch_page(cat_url)
        if not html:
            print(f"    Skipping {category} (fetch failed)")
            continue

        sample_links = _parse_sample_links(html)[:max_per_category]
        if not sample_links:
            print(f"    No links found for {category}")
            continue

        fetched = 0
        for link in sample_links:
            page_html = _fetch_page(link)
            if not page_html:
                continue
            text = _parse_sample_text(page_html)
            if text and len(text) > 150:
                note_id = f"MT_{len(notes_raw):05d}"
                notes_raw[note_id] = {
                    "note_id":   note_id,
                    "text":      text,
                    "category":  category,
                    "url":       link,
                }
                fetched += 1
            time.sleep(0.8)

        print(f"    Fetched {fetched} notes")

    print(f"[MTSamples] Total notes scraped: {len(notes_raw)}")
    return notes_raw


def _assign_notes_to_admissions(admissions_df: pd.DataFrame,
                                 notes_raw: dict,
                                 patients_df: pd.DataFrame) -> dict:
    """
    Map scraped MTSamples notes to patient admissions by DRG group.
    Each admission gets assigned one note from a relevant category.
    """
    # Group notes by category
    cat_notes = {}
    for nid, nd in notes_raw.items():
        cat = nd["category"]
        cat_notes.setdefault(cat, []).append(nid)

    pt_lookup = patients_df.set_index("patient_id").to_dict("index")
    notes_out = {}
    rng = np.random.default_rng(42)

    for _, adm in admissions_df.iterrows():
        drg  = adm["drg_group"]
        preferred_cats = DRG_TO_MTSAMPLES.get(drg, ["Discharge Summary", "General Medicine"])

        # Find any note from a preferred category
        chosen_nid = None
        for cat in preferred_cats:
            candidates = cat_notes.get(cat, [])
            if candidates:
                chosen_nid = rng.choice(candidates)
                break

        # Fallback: any note
        if chosen_nid is None and notes_raw:
            chosen_nid = rng.choice(list(notes_raw.keys()))

        if chosen_nid is None:
            continue

        base = notes_raw[chosen_nid]
        note_id = f"N_{adm['admission_id']}"
        readmit = int(adm["readmitted_30d"])

        # Annotate the note with patient context header
        pt = pt_lookup.get(adm["patient_id"], {})
        header = (
            f"[PATIENT CONTEXT — CLINICALPULSE ANNOTATION]\n"
            f"Patient ID: {adm['patient_id']} | DRG: {drg} | "
            f"LOS: {adm['los_days']} days | "
            f"Disposition: {adm['discharge_disposition']} | "
            f"Prior Admissions (12m): {adm['prior_admissions_12m']} | "
            f"Outcome: {'Readmitted within 30 days' if readmit else 'Not readmitted'}\n"
            f"{'=' * 60}\n\n"
        )

        notes_out[note_id] = {
            "note_id":      note_id,
            "admission_id": adm["admission_id"],
            "patient_id":   adm["patient_id"],
            "drg_group":    drg,
            "readmitted":   readmit,
            "compliance":   "unknown",
            "source_url":   base["url"],
            "mt_category":  base["category"],
            "text":         header + base["text"],
        }

    return notes_out


# ── Orchestrator ───────────────────────────────────────────────────────────────

def load_all_data(sample_size: int = 20000, force: bool = False) -> dict:
    os.makedirs(RAW_DIR, exist_ok=True)

    patients_path   = os.path.join(RAW_DIR, "patients.csv")
    admissions_path = os.path.join(RAW_DIR, "admissions.csv")
    labs_path       = os.path.join(RAW_DIR, "labs.csv")
    notes_path      = os.path.join(RAW_DIR, "notes.json")

    if not force and all(os.path.exists(p) for p in
                         [patients_path, admissions_path, labs_path, notes_path]):
        print("[DataLoader] Loading cached data from disk...")
        return {
            "patients":   pd.read_csv(patients_path),
            "admissions": pd.read_csv(admissions_path),
            "labs":       pd.read_csv(labs_path),
            "notes":      json.load(open(notes_path)),
        }

    # ── Load Kaggle data ───────────────────────────────────────────────────────
    kaggle_data = load_kaggle_data(sample_size=sample_size)
    patients_df   = kaggle_data["patients"]
    admissions_df = kaggle_data["admissions"]
    labs_df       = kaggle_data["labs"]

    # ── Scrape MTSamples notes ─────────────────────────────────────────────────
    notes_raw = scrape_mtsamples(max_per_category=15)
    notes     = _assign_notes_to_admissions(admissions_df, notes_raw, patients_df)

    # ── Save to disk ───────────────────────────────────────────────────────────
    patients_df.to_csv(patients_path, index=False)
    admissions_df.to_csv(admissions_path, index=False)
    labs_df.to_csv(labs_path, index=False)
    with open(notes_path, "w") as f:
        json.dump(notes, f)

    print(f"[DataLoader] Saved all data to {RAW_DIR}")
    return {"patients": patients_df, "admissions": admissions_df,
            "labs": labs_df, "notes": notes}
