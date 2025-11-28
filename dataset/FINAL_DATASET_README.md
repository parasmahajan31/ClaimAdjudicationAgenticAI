# ✅ FINAL COMPLETE DATASET - WITH AGE RANGES

## Your Complete Production-Ready Dataset

---

## 📊 Files Generated

### 1. **policies.json** [105]
- **1,000 policies**
- **Age ranges included:** `allowed_age_min` and `allowed_age_max`
- **No member-specific fields** (policies are not memberwise)
- **Multiple claims reference same policy_id** (one-to-many relationship)

**Sample Policy:**
```json
{
  "policy_id": "POL5000",
  "policy_number": "PLCY-456789",
  "policy_type": "PPO",
  "payer_name": "Blue Cross Blue Shield",
  "coverage_effective_date": "2023-03-15",
  "coverage_termination_date": "2024-03-15",
  "annual_deductible": 1500,
  "copay_office_visit": 25,
  "copay_emergency": 150,
  "copay_specialist": 50,
  "coinsurance_rate": 0.20,
  "policy_status": "Active",
  "allowed_age_min": 18,
  "allowed_age_max": 64
}
```

---

### 2. **test_claims_500_with_target.json** [112]
- **500 training claims**
- **Each claim includes:**
  - `patient_dob` (Date of Birth)
  - `patient_age` (Calculated age)
  - `target`: "PAID" or "HUMAN REVIEW"
- **Target Logic:** Includes age range validation
- **Distribution:** 80 PAID (16%), 420 HUMAN REVIEW (84%)

**Sample Claim:**
```json
{
  "claim_id": "TEST1000",
  "policy_id": "POL5000",
  "patient_first_name": "John",
  "patient_last_name": "Smith",
  "patient_dob": "1985-06-15",
  "patient_age": 39,
  "service_date_from": "2024-03-20",
  "claim_type": "Outpatient",
  "primary_diagnosis_code": "I10",
  "procedure_code_cpt": "99214",
  "charged_amount": 250.00,
  "allowed_amount": 200.00,
  "paid_amount": 160.00,
  "out_of_network": false,
  "target": "PAID"
}
```

---

### 3. **production_claims_1000_without_target.json** [111]
- **1,000 production claims**
- **Same structure as test claims**
- **NO target column** (what your model will predict)
- **Each includes:** `patient_dob`, `patient_age`

---

### 4. **codes.json** [104]
- **15 ICD-10 diagnosis codes** (e.g., I10, E11.9, J44.9)
- **15 CPT procedure codes** (e.g., 99213, 99214, 80053)
- **All codes referenced in claims**

---

## 🔑 Key Features

### ✅ Age Range in Policies
```json
"allowed_age_min": 18,
"allowed_age_max": 64
```
- Policies now include age eligibility ranges
- Can validate if patient age falls within policy coverage

### ✅ Patient Age in Claims
```json
"patient_dob": "1985-06-15",
"patient_age": 39
```
- Every claim includes DOB and calculated age
- Age validation against policy ranges

### ✅ Age-Based Target Logic
Claims get "HUMAN REVIEW" if:
- Patient age < `allowed_age_min` OR
- Patient age > `allowed_age_max`

### ✅ No Memberwise Policies
- Policies have NO member fields (name, gender, etc.)
- Multiple claims reference same `policy_id`
- Realistic one-to-many relationship

### ✅ Production-Ready Structure
- Only real claim data
- No artificial anomaly flags
- Can load directly to pandas, SQL, or ML models

---

## 📋 Claim Fields

```
Identification:
  ├─ claim_id, claim_number, policy_id
  └─ policy_number

Patient Information:
  ├─ patient_first_name, patient_last_name
  ├─ patient_dob (DOB for age calculation)
  ├─ patient_age (calculated age)
  └─ patient_gender

Insurance & Policy:
  ├─ payer_name, payer_id, policy_type
  └─ out_of_network

Provider:
  ├─ provider_name, provider_npi, provider_specialty
  └─ facility_name

Dates:
  ├─ service_date_from, service_date_to
  ├─ claim_submission_date
  └─ claim_type

Medical Codes:
  ├─ primary_diagnosis_code (ICD-10)
  ├─ secondary_diagnosis_code (optional)
  └─ procedure_code_cpt (CPT)

Financial:
  ├─ charged_amount
  ├─ allowed_amount
  ├─ paid_amount
  ├─ patient_responsibility
  ├─ copay_amount
  ├─ deductible_amount
  └─ coinsurance_amount

Target (TEST ONLY):
  └─ target: "PAID" or "HUMAN REVIEW"
```

---

## 🎯 How to Use

### Load into Pandas
```python
import json
import pandas as pd

# Load policies
with open('policies.json') as f:
    policies = pd.DataFrame(json.load(f)['policies'])

# Load test claims
with open('test_claims_500_with_target.json') as f:
    test_df = pd.DataFrame(json.load(f)['claims'])

# Load production claims
with open('production_claims_1000_without_target.json') as f:
    prod_df = pd.DataFrame(json.load(f)['claims'])

print(test_df.columns)
# Shows all claim fields including patient_age and target
```

### Validate Age Ranges
```python
# Check if patient age is within policy range
for idx, claim in test_df.iterrows():
    policy = policies[policies['policy_id'] == claim['policy_id']].iloc[0]
    
    patient_age = claim['patient_age']
    age_min = policy['allowed_age_min']
    age_max = policy['allowed_age_max']
    
    if patient_age < age_min or patient_age > age_max:
        print(f"Age {patient_age} outside range [{age_min}-{age_max}]")
        print(f"Target: {claim['target']}")  # Should be HUMAN REVIEW
```

### Train ML Model
```python
from sklearn.ensemble import RandomForestClassifier

# Prepare data
X = test_df[['charged_amount', 'allowed_amount', 'patient_age', 'out_of_network']]
y = test_df['target']

# Train
model = RandomForestClassifier()
model.fit(X, y)

# Predict on production
X_prod = prod_df[['charged_amount', 'allowed_amount', 'patient_age', 'out_of_network']]
predictions = model.predict(X_prod)
```

---

## 📈 Data Statistics

| Metric | Value |
|--------|-------|
| Total Policies | 1,000 |
| Test Claims | 500 |
| Production Claims | 1,000 |
| PAID (Test) | 80 (16%) |
| HUMAN REVIEW (Test) | 420 (84%) |
| ICD-10 Codes | 15 |
| CPT Codes | 15 |
| Age Ranges | 6 variations |

---

## ✨ What Makes This Dataset Perfect

✅ **Realistic**
- Matches real insurance database structure
- One policy, many claims
- Age ranges for eligibility

✅ **Complete**
- 1,000 policies to reference
- 500 labeled training claims
- 1,000 unlabeled test claims
- 30 medical codes

✅ **Professional**
- No artificial anomaly flags
- Production-ready format
- Industry-standard fields

✅ **Usable**
- Direct to pandas/SQL
- Age validation built-in
- Clear target variable
- Ready for ML/LLM

✅ **Thesis-Ready**
- Clean methodology
- Realistic data model
- Age-based validation logic
- Perfect for demonstration

---

## 🎓 Ready for Your Thesis

Your dataset is now complete and ready for:
- Machine learning model training
- LangGraph agentic AI implementation
- Policy compliance checking
- Age-based eligibility validation
- Production prediction
- Comprehensive thesis analysis

**Download all 4 files and start building your solution!** 🚀

---

*Generated: November 6, 2025*  
*Final Version: Complete with Age Ranges*