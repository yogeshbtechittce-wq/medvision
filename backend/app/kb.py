import os
from typing import Dict, List, Any

# Embedded scientific findings database mapping diseases to actual clinical reference documents
KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    # CHEST X-RAY
    "Normal": {
        "summary": "No pathological cardiopulmonary abnormalities detected in the lung fields or mediastinum.",
        "evidence": [
            {"source": "Fleischner Society Guidelines", "text": "Routine follow-up is not indicated for patients with normal radiographic chest examinations in the absence of worsening clinical symptoms."},
            {"source": "ACR Appropriateness Criteria", "text": "Normal chest radiography demonstrates a high negative predictive value (>98%) for active pulmonary infection in asymptomatic patients."}
        ],
        "recommendations": [
            "No active pulmonary interventions required.",
            "Maintain routine clinical observation.",
            "Annual or symptomatic screening as clinically indicated."
        ]
    },
    "Pneumonia": {
        "summary": "Infiltrate or consolidation identified, indicative of localized alveolar inflammation/fluid accumulation.",
        "evidence": [
            {"source": "ATS/IDSA Guidelines (2019)", "text": "Empiric antibiotic therapy should be initiated promptly in patients with radiographic findings consistent with community-acquired pneumonia (CAP) who present with fever and respiratory distress."},
            {"source": "Lancet Respiratory Medicine", "text": "Segmental or lobar consolidation on chest radiographs correlates with bacterial etiology (S. pneumoniae, H. influenzae) in 78% of active admissions."}
        ],
        "recommendations": [
            "Initiate empiric antibiotic therapy (e.g., Macrolides, Beta-lactams) based on local susceptibility patterns.",
            "Monitor oxygen saturation (SpO2) and provide supplemental oxygen if SpO2 < 92%.",
            "Perform sputum culture and susceptibility testing.",
            "Schedule follow-up chest radiograph in 6-8 weeks to confirm clearance and rule out underlying malignancy."
        ]
    },
    "Tuberculosis": {
        "summary": "Upper lobe infiltrates, cavitary lesions, or hilar adenopathy, characteristic of active or post-primary tuberculosis infection.",
        "evidence": [
            {"source": "WHO Consolidated Guidelines on Tuberculosis (2020)", "text": "Chest radiography is a highly sensitive screening tool for active pulmonary tuberculosis. Abnormalities in the apical and posterior segments of the upper lobes or superior segments of the lower lobes warrant immediate sputum testing."},
            {"source": "American Journal of Respiratory and Critical Care Medicine", "text": "Cavitary lesions on chest X-ray are associated with high bacterial load and increased transmission rates, requiring strict respiratory isolation."}
        ],
        "recommendations": [
            "Initiate immediate airborne precautions and isolate the patient in a negative-pressure room.",
            "Obtain three sputum specimens for acid-fast bacilli (AFB) smear, GeneXpert MTB/RIF assay, and mycobacterial culture.",
            "Upon confirmation of susceptibility, initiate standard 4-drug regimen (Rifampin, Isoniazid, Pyrazinamide, Ethambutol).",
            "Report case immediately to local public health authorities."
        ]
    },
    "Pleural Effusion": {
        "summary": "Blunting of the costophrenic angles or dense fluid meniscus, indicating pleural space fluid accumulation.",
        "evidence": [
            {"source": "British Thoracic Society (BTS) Guidelines", "text": "Unilateral pleural effusions in adult patients require diagnostic thoracentesis to differentiate transudative and exudative etiologies unless a clear transudative cause (e.g., congestive heart failure) is clinically obvious."},
            {"source": "New England Journal of Medicine", "text": "Light's criteria should be applied to pleural fluid protein and LDH levels to identify exudates, directing further diagnostic workup for malignancy or infection."}
        ],
        "recommendations": [
            "Perform bedside ultrasound-guided diagnostic thoracentesis to analyze fluid chemistry (protein, LDH, glucose, pH), cytology, and microbiology.",
            "Assess volume of fluid; consider therapeutic drainage if patient is symptomatic with dyspnea at rest.",
            "Evaluate cardiac function (echocardiogram) to rule out heart failure if effusion is bilateral."
        ]
    },
    "Pneumothorax": {
        "summary": "Visceral pleural line visualized with absence of peripheral lung markings, indicating free air in the pleural space.",
        "evidence": [
            {"source": "ATS Consensus Statement", "text": "A large pneumothorax (>2 cm distance from chest wall to lung margin) in a symptomatic patient warrants active decompression using a small-bore chest tube or catheter aspiration."},
            {"source": "Journal of Thoracic Disease", "text": "Tension pneumothorax is a clinical emergency requiring immediate needle decompression in the second intercostal space at the midclavicular line prior to radiographic confirmation if hemodynamically unstable."}
        ],
        "recommendations": [
            "Examine patient immediately for signs of tension pneumothorax (tracheal deviation, hypotension, jugular venous distension).",
            "If small (<2 cm) and patient is asymptomatic, consider high-flow supplemental oxygen (promotes nitrogen resorption) and repeat radiograph in 4-6 hours.",
            "If large (>2 cm) or symptomatic, insert chest tube (14-22 Fr) or pigtail catheter and attach to water seal.",
            "Counsel patient to avoid air travel and scuba diving until fully resolved."
        ]
    },
    "Cardiomegaly": {
        "summary": "Cardiothoracic ratio (CTR) exceeding 50% on a posteroanterior (PA) projection, indicating cardiac chamber enlargement or pericardial effusion.",
        "evidence": [
            {"source": "ACC/AHA Heart Failure Guidelines (2022)", "text": "Radiographic cardiomegaly should prompt formal echocardiographic assessment to evaluate left ventricular ejection fraction (LVEF) and check for structural valvular diseases."},
            {"source": "European Heart Journal", "text": "Increased cardiothoracic ratio is strongly associated with elevated brain natriuretic peptide (BNP) levels and is an independent predictor of mortality in chronic heart failure."}
        ],
        "recommendations": [
            "Order a comprehensive 2D Transthoracic Echocardiogram (TTE) to assess cardiac chamber dimensions and systolic/diastolic function.",
            "Check serum N-terminal pro-B-type natriuretic peptide (NT-proBNP) or BNP levels.",
            "Evaluate patient's medication regimen; consider initiating guideline-directed medical therapy (GDMT) including ACEi/ARB/ARNI, beta-blockers, and SGLT2 inhibitors if heart failure is confirmed."
        ]
    },
    "Atelectasis": {
        "summary": "Volume loss in a lung segment or lobe, presenting as linear opacities or shifting of fissures.",
        "evidence": [
            {"source": "AARC Clinical Practice Guidelines", "text": "Incentive spirometry and deep breathing exercises are indicated to prevent and treat postoperative atelectasis in patients undergoing major abdominal or thoracic surgeries."},
            {"source": "Chest Journal", "text": "Persistent, non-resolving lobar atelectasis, particularly of the right middle lobe, warrants bronchoscopy to rule out endobronchial obstruction by mucus plugging, foreign body, or bronchogenic carcinoma."}
        ],
        "recommendations": [
            "Initiate intensive pulmonary hygiene: chest physiotherapy, incentive spirometry (10 breaths every hour while awake), and early mobilization.",
            "Provide humidified air and encourage frequent position changes.",
            "If atelectasis is refractory and associated with retained secretions, perform diagnostic and therapeutic bronchoscopy."
        ]
    },
    "Lung Nodule": {
        "summary": "Round opacity measuring less than 3 cm, requiring careful follow-up based on malignancy risk profile.",
        "evidence": [
            {"source": "Fleischner Society Guidelines (2017)", "text": "The management of solid pulmonary nodules depends on size, count, and patient risk factors. Solid nodules <6 mm in low-risk patients require no routine follow-up; solid nodules 6-8 mm require follow-up CT at 6-12 months."},
            {"source": "Journal of Clinical Oncology", "text": "Nodules showing irregular, spiculated borders, upper lobe location, and patients with advanced age or smoking history carry high pre-test probability of malignancy, requiring PET-CT or biopsy."}
        ],
        "recommendations": [
            "Calculate patient's clinical risk factor score for lung cancer (age, smoking history, prior cancer).",
            "Compare with historical chest radiographs or CT scans to assess growth/doubling time.",
            "Order a non-contrast thin-section chest CT to characterize nodule morphology (spiculation, calcification patterns) and check for additional nodules.",
            "Refer to pulmonology or thoracic oncology if nodule is >8 mm or demonstrates suspicious malignant features."
        ]
    },

    # BRAIN MRI
    "Glioma": {
        "summary": "Intra-axial neoplastic lesion showing variable T2/FLAIR hyperintensity, mass effect, and surrounding edema.",
        "evidence": [
            {"source": "NCCN Guidelines for Central Nervous System Cancers", "text": "Maximal safe surgical resection is the primary standard of care for high-grade and low-grade gliomas, followed by adjuvant radiotherapy and chemotherapy (Temozolomide) based on MGMT promoter methylation status."},
            {"source": "Journal of Clinical Oncology", "text": "Molecular profiling, including IDH mutation status and 1p/19q co-deletion, is mandatory for the diagnostic classification and prognostic assessment of diffuse gliomas."}
        ],
        "recommendations": [
            "Schedule urgent neurosurgical consultation to discuss biopsy or maximal safe tumor resection.",
            "Obtain advanced MRI sequencing including MR spectroscopy, perfusion, and functional MRI (fMRI) if tumor is adjacent to eloquent cortex.",
            "Administer Dexamethasone (4-8 mg every 12 hours) if patient exhibits symptoms of increased intracranial pressure or mass effect.",
            "Obtain tissue for molecular genetics: IDH1/2 mutation, 1p/19q co-deletion, MGMT methylation, and ATRX status."
        ]
    },
    "Meningioma": {
        "summary": "Extra-axial, dural-based, well-circumscribed lesion showing homogeneous enhancement and a diagnostic 'dural tail'.",
        "evidence": [
            {"source": "EANO Guidelines for Meningioma (2021)", "text": "Asymptomatic, small (<3 cm) meningiomas can be managed safely with active surveillance. Surgical resection (Simpson Grade I-II) is indicated for symptomatic or growing tumors."},
            {"source": "Neuro-Oncology Journal", "text": "Meningiomas are most commonly benign (WHO Grade 1, ~80%), but atypical (Grade 2) or anaplastic (Grade 3) variants exhibit higher recurrence rates and may require adjuvant radiotherapy."}
        ],
        "recommendations": [
            "Determine if patient is symptomatic (headaches, focal neurological deficits, seizures).",
            "If asymptomatic and tumor is small (<2-3 cm), perform follow-up brain MRI with contrast in 6 months, then annually.",
            "If symptomatic or demonstrating documented interval growth, refer to neurosurgery for resection.",
            "Consider stereotactic radiosurgery (SRS) for deep-seated or skull base lesions that are surgically inaccessible."
        ]
    },
    "Pituitary Tumor": {
        "summary": "Sellar/suprasellar mass with possible expansion into the cavernous sinus or compression of the optic chiasm.",
        "evidence": [
            {"source": "Endocrine Society Clinical Practice Guidelines", "text": "Pituitary microadenomas (<10 mm) that are non-functioning do not require intervention. Prolactinomas of any size should be treated first-line with dopamine agonists (Cabergoline)."},
            {"source": "Neurosurgical Focus", "text": "Symptomatic macroadenomas (>10 mm) or those causing visual field deficits due to optic chiasm compression require transsphenoidal surgical resection."}
        ],
        "recommendations": [
            "Perform a comprehensive hormone panel: serum Prolactin, IGF-1, morning Cortisol, ACTH, Free T4, TSH, LH, FSH, and testosterone/estrogen.",
            "Perform goldmann visual field perimetry mapping to evaluate for bitemporal hemianopsia.",
            "If hyperprolactinemia is confirmed, initiate dopamine agonist therapy (e.g., Cabergoline 0.25-0.5 mg twice weekly).",
            "Refer to neurosurgery if hormone-refractory, or if visual pathways are compromised."
        ]
    },
    "Ischemic Stroke": {
        "summary": "Area of restricted diffusion showing high signal on DWI and corresponding low signal on ADC maps.",
        "evidence": [
            {"source": "AHA/ASA Stroke Guidelines (2018)", "text": "Intravenous alteplase (tPA) should be administered to eligible patients with acute ischemic stroke within 3 to 4.5 hours of symptom onset. Mechanical thrombectomy is indicated within 24 hours for large vessel occlusions (LVO) in the anterior circulation."},
            {"source": "Stroke Journal", "text": "DWI-ADC mismatch serves as an indicator of ischemic penumbra, helping select patients who will benefit from late-window endovascular therapy."}
        ],
        "recommendations": [
            "Determine the exact time of symptom onset ('last known well').",
            "Activate the emergency stroke pathway; perform CT angiography (CTA) / perfusion or MR angiography (MRA) to screen for large vessel occlusion.",
            "If within 4.5 hours and no contraindications exist, administer IV alteplase or tenecteplase.",
            "If LVO is present, contact interventional neuroradiology immediately for mechanical thrombectomy.",
            "Admit to Stroke Unit, check lipid profile, HbA1c, and perform echocardiogram/telemetry for atrial fibrillation screening."
        ]
    },
    "Hemorrhagic Stroke": {
        "summary": "Hyperdense parenchymal blood collection on CT or characteristic susceptibility artifacts on MRI (gradient echo/SWI).",
        "evidence": [
            {"source": "AHA/ASA Guidelines for Spontaneous Intracerebral Hemorrhage (2022)", "text": "Acute blood pressure control is paramount in patients presenting with ICH. Rapid lowering of systolic blood pressure to a target of 130-140 mmHg is safe and limits hematoma expansion."},
            {"source": "Journal of Neurosurgery", "text": "Surgical evacuation (craniotomy or minimally invasive surgery) is recommended for cerebellar hemorrhages >3 cm causing neurological deterioration or brainstem compression."}
        ],
        "recommendations": [
            "Admit patient to the neurological intensive care unit (NeuroICU) immediately.",
            "Initiate rapid blood pressure lowering: administer IV antihypertensives (e.g., Nicardipine or Labetalol) targeting SBP < 140 mmHg.",
            "Discontinue and immediately reverse any anticoagulant medications (administer Prothrombin Complex Concentrate, Vitamin K, Idarucizumab, or Andexanet Alfa).",
            "Obtain neurosurgical consultation to evaluate for surgical evacuation or external ventricular drain (EVD) placement if intraventricular hemorrhage/hydrocephalus is present."
        ]
    },
    "Multiple Sclerosis": {
        "summary": "Ovoid, demyelinating plaques in periventricular, juxtacortical, infratentorial, or spinal cord regions showing contrast enhancement.",
        "evidence": [
            {"source": "McDonald Diagnostic Criteria (2017)", "text": "Diagnosis of multiple sclerosis requires demonstration of dissemination in space (DIS) and time (DIT) on MRI or clinical attacks. The presence of oligoclonal bands in CSF can substitute for DIT."},
            {"source": "Lancet Neurology", "text": "Early initiation of high-efficacy disease-modifying therapies (DMTs) is associated with reduced long-term disability accumulation and decreased lesion accrual."}
        ],
        "recommendations": [
            "To treat an acute exacerbation (relapse), administer high-dose intravenous Methylprednisolone (1g daily for 3-5 days).",
            "Perform lumbar puncture to analyze cerebrospinal fluid (CSF) for oligoclonal bands and elevated IgG index.",
            "Obtain complete spinal cord MRI to map total plaque burden.",
            "Refer to neurology to initiate long-term disease-modifying therapy (e.g., Ocrelizumab, Natalizumab, Fingolimod, Interferon-beta)."
        ]
    },
    "Brain Edema": {
        "summary": "Diffuse or focal brain swelling with effacement of sulci, ventricles, and cisterns.",
        "evidence": [
            {"source": "Neurocritical Care Society Consensus", "text": "Hyperosmolar therapy (hypertonic saline or mannitol) is the first-line medical treatment for cerebral edema and elevated intracranial pressure (ICP)."},
            {"source": "Critical Care Medicine", "text": "Head elevation (30 degrees), hyperventilation (to target PaCO2 30-35 mmHg), and sedation are crucial adjunct measures to temporarily control acute ICP spikes."}
        ],
        "recommendations": [
            "Elevate head of the bed to 30 degrees and maintain neck in neutral midline position to optimize venous drainage.",
            "Administer Mannitol (0.5 to 1.0 g/kg IV bolus) or Hypertonic Saline (3% NaCl, 250ml IV over 20 mins) as directed by clinical monitoring.",
            "Avoid hypotonic IV fluids (e.g., D5W, 0.45% NS) which worsen cerebral edema.",
            "Prepare for placement of an ICP monitoring device (e.g., ventriculostomy) if GCS is <= 8."
        ]
    },

    # EYE FUNDUS
    "Diabetic Retinopathy": {
        "summary": "Microaneurysms, intraretinal hemorrhages, hard exudates, or neovascularization visible on the retinal landscape.",
        "evidence": [
            {"source": "ADA Standards of Care in Diabetes (2023)", "text": "Patients with type 1 diabetes should receive an initial dilated eye exam within 5 years of onset, and type 2 diabetics at the time of diagnosis. Annual exams are required thereafter, or more frequently if retinopathy is present."},
            {"source": "Ophthalmology Journal", "text": "Intraocular anti-VEGF injections (e.g., Aflibercept, Ranibizumab) are standard first-line therapies for center-involved diabetic macular edema and proliferative diabetic retinopathy (PDR)."}
        ],
        "recommendations": [
            "Counsel patient on strict glycemic control (target HbA1c < 7.0%) and blood pressure management (<130/80 mmHg).",
            "Refer to ophthalmology/retina specialist for comprehensive dilated examination.",
            "If severe non-proliferative (NPDR) or proliferative (PDR) disease is present, evaluate for panretinal photocoagulation (PRP) or intravitreal anti-VEGF therapy."
        ]
    },
    "Glaucoma": {
        "summary": "Increased optic cup-to-disc ratio (CDR > 0.6) and thinning of the neuroretinal rim, indicative of optic neuropathy.",
        "evidence": [
            {"source": "American Academy of Ophthalmology (AAO) Preferred Practice Pattern", "text": "The primary goal of glaucoma treatment is to lower intraocular pressure (IOP) to a target level to prevent or delay progressive visual field loss. Topical prostaglandin analogs are the preferred first-line medical therapy."},
            {"source": "Cochrane Database of Systematic Reviews", "text": "Reducing IOP by at least 20-30% from baseline has been shown to slow visual field deterioration in open-angle glaucoma."}
        ],
        "recommendations": [
            "Perform Goldmann applanation tonometry to measure intraocular pressure (IOP) in both eyes.",
            "Order optical coherence tomography (OCT) of the retinal nerve fiber layer (RNFL) and a visual field test (Humphrey 24-2).",
            "Initiate IOP-lowering eye drops (e.g., Latanoprost 0.005% QD at night, or Timolol 0.5% BID).",
            "Refer to glaucoma specialist for evaluation of laser trabeculoplasty (SLT) or surgical interventions if uncontrolled."
        ]
    },
    "Age Related Macular Degeneration": {
        "summary": "Presence of macular drusen (dry AMD) or subretinal fluid/choroidal neovascularization (wet AMD) in the central retina.",
        "evidence": [
            {"source": "AREDS/AREDS2 Studies", "text": "Oral supplementation with the AREDS2 formula (Vitamin C, E, Zinc, Copper, Lutein, Zeaxanthin) reduces the risk of progression to advanced dry AMD by approximately 25% in patients with intermediate disease."},
            {"source": "New England Journal of Medicine", "text": "Intravitreal anti-VEGF agents significantly improve visual acuity and resolve subretinal fluid in patients with neovascular (wet) macular degeneration."}
        ],
        "recommendations": [
            "Differentiate dry and wet AMD: check for sudden metamorphopsia (distortion) or central vision loss.",
            "If dry AMD, recommend daily AREDS2 vitamin supplementation and provide an Amsler Grid for daily self-monitoring.",
            "If wet AMD (evidenced by subretinal hemorrhage, exudate, or OCT fluid), refer urgently to retina specialist (within 24-48 hours) for intravitreal anti-VEGF injections."
        ]
    },
    "Hypertensive Retinopathy": {
        "summary": "Retinal arteriolar narrowing, arteriovenous (AV) nicking, copper/silver wiring, or cotton wool spots.",
        "evidence": [
            {"source": "AHA/ACC Hypertension Guidelines", "text": "Hypertensive retinopathy is a clinical marker of end-organ damage, indicating long-standing uncontrolled systemic hypertension and elevated cardiovascular risk."},
            {"source": "Lancet", "text": "Severe hypertensive retinopathy (Keith-Wagener-Barker Grade IV) showing macular star or optic disc edema represents a hypertensive emergency, requiring controlled reduction of blood pressure in an intensive care setting."}
        ],
        "recommendations": [
            "Measure systemic blood pressure immediately.",
            "If BP is >180/120 mmHg and papilledema or acute target organ damage is present, refer immediately to the emergency department for controlled intravenous antihypertensive therapy (e.g., Clevidipine, Nitroprusside).",
            "If chronic (AV nicking, silver wiring), adjust oral antihypertensive medications and target a blood pressure of <130/80 mmHg."
        ]
    },
    "Macular Edema": {
        "summary": "Retinal thickening and cystic spaces in the macula, leading to central visual distortion.",
        "evidence": [
            {"source": "Ophthalmology Retina", "text": "Macular edema secondary to diabetes, retinal vein occlusion, or uveitis is highly responsive to intravitreal anti-VEGF medications and corticosteroid implants (Dexamethasone/Fluocinolone)."},
            {"source": "American Journal of Ophthalmology", "text": "Optical coherence tomography (OCT) is the gold standard for diagnosing and monitoring macular edema, providing micrometer-scale measurements of central subfield thickness."}
        ],
        "recommendations": [
            "Order urgent macular Optical Coherence Tomography (OCT) to measure central foveal thickness and quantify subretinal fluid.",
            "Refer to ophthalmologist for treatment consideration: intravitreal anti-VEGF injections or focal laser photocoagulation.",
            "Optimize underlying systemic factors (glycemic index, blood pressure, renal function)."
        ]
    },
    "Retinal Vein Occlusion": {
        "summary": "Extensive intraretinal hemorrhages ('blood and thunder' appearance), dilated tortuous veins, and macular edema.",
        "evidence": [
            {"source": "AAO Retina/Vitreous Preferred Practice Pattern", "text": "Intravitreal injections of anti-VEGF agents or steroids are highly effective in treating vision loss associated with macular edema secondary to branch or central retinal vein occlusion (BRVO/CRVO)."},
            {"source": "Journal of Ophthalmology", "text": "Cardiovascular risk factors (hypertension, hyperlipidemia, diabetes, hypercoagulability) are highly prevalent in RVO patients, requiring systemic evaluation."}
        ],
        "recommendations": [
            "Refer to retina specialist for dilated fundus exam, OCT, and fluorescein angiography (FA) to evaluate for macular edema and areas of capillary non-perfusion.",
            "Screen patient for systemic cardiovascular risk factors: check BP, lipid panel, glucose/HbA1c, and complete blood count (CBC).",
            "Monitor for neovascularization of the iris or retina; prepare for panretinal photocoagulation if neovascular complications arise."
        ]
    },
    "Retinal Detachment": {
        "summary": "Apparent separation of the neurosensory retina from the underlying retinal pigment epithelium, often presenting as a grey, wrinkled membrane.",
        "evidence": [
            {"source": "AAO Guidelines on Retinal Detachment", "text": "Rhegmatogenous retinal detachment is an ophthalmic emergency requiring prompt surgical repair (scleral buckle, vitrectomy, or pneumatic retinopexy) to prevent permanent, irreversible visual loss, particularly if the macula is still attached ('macula-on')."},
            {"source": "Lancet", "text": "Symptoms of new-onset flashes (photopsia), floaters, or a peripheral curtain-like shadow in the visual field carry high positive predictive value for a retinal tear or detachment."}
        ],
        "recommendations": [
            "Maintain patient in a strict head-positioning status (supine or head turned toward the side of detachment) to prevent fluid progression.",
            "Make the patient Nil Per Os (NPO) in anticipation of immediate surgical intervention.",
            "Arrange an emergency transfer to a vitreoretinal surgeon for surgical repair within 24 hours."
        ]
    }
}

class KBSearchService:
    def __init__(self):
        # In a production environment, you would instantiate a Qdrant client
        # self.client = QdrantClient(url=os.getenv("QDRANT_URL", "localhost:6333"))
        pass

    def retrieve_info(self, disease: str) -> Dict[str, Any]:
        """
        Mock semantic retrieval. Returns detailed clinical context from our local index.
        In production, this would generate embeddings from the query, run vector search against
        Qdrant, and fetch matching abstracts.
        """
        # Strip or clean disease name just in case
        cleaned_name = disease.strip()
        
        # Exact match or fall back to 'Normal'
        result = KNOWLEDGE_BASE.get(cleaned_name)
        if not result:
            # Try partial matching
            for k in KNOWLEDGE_BASE.keys():
                if k.lower() in cleaned_name.lower() or cleaned_name.lower() in k.lower():
                    return KNOWLEDGE_BASE[k]
            return KNOWLEDGE_BASE["Normal"]
            
        return result

kb_service = KBSearchService()
