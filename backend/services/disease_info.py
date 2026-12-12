"""General educational information about the five classes (for the Case Report page).

This is textbook-level background written for students, NOT patient-specific advice, and it is NOT produced by the model.
The model only outputs five probabilities. `dataset_note` says what the class actually means in THIS project's training data.
"""
from __future__ import annotations

from typing import Any, Dict

DISEASE_INFO: Dict[str, Dict[str, Any]] = {
    "COVID-19": {
        "tagline": "Viral lung infection caused by SARS-CoV-2",
        "description": ("COVID-19 is an infectious disease caused by the SARS-CoV-2 virus. It mainly affects the respiratory system "
                        "and ranges from no symptoms to severe viral pneumonia with breathing failure."),
        "symptoms": ["Fever or chills", "Dry or productive cough", "Tiredness and body aches", "Shortness of breath",
                     "Loss of taste or smell", "Sore throat, headache", "Some people have no symptoms"],
        "causes": ["Infection with the SARS-CoV-2 virus", "Spread through respiratory droplets and aerosols from an infected person",
                   "Higher risk of severe disease with older age, chronic illness or weak immunity"],
        "ct_features": ["Ground-glass opacities (hazy areas), often in both lungs", "Peripheral and subpleural distribution, frequently in the lower lobes",
                        "“Crazy-paving” pattern (ground glass with thickened septa)", "Consolidation may appear later in the course",
                        "Pleural effusion and enlarged lymph nodes are uncommon"],
        "ct_note": "CT findings overlap with other viral pneumonias; COVID-19 is confirmed with laboratory tests (e.g. RT-PCR), not by CT alone.",
        "dataset_note": "In this project: confirmed COVID-19 cases from the COVID-CT-MD dataset.",
    },
    "Pneumonia": {
        "tagline": "Infection of the lung air sacs",
        "description": ("Pneumonia is an infection that inflames the air sacs (alveoli) of one or both lungs, which may fill with fluid or pus. "
                        "It can be caused by bacteria, viruses or fungi."),
        "symptoms": ["Cough, often with phlegm", "Fever, chills and sweating", "Chest pain when breathing or coughing",
                     "Shortness of breath", "Tiredness, loss of appetite"],
        "causes": ["Bacteria (for example Streptococcus pneumoniae)", "Viruses such as influenza or RSV", "Less commonly fungi",
                   "Higher risk in infants, older adults, smokers and people with chronic disease"],
        "ct_features": ["Consolidation: dense, fluid-filled lung area, lobar or patchy", "Air bronchograms (air-filled airways seen inside the consolidation)",
                        "Surrounding ground-glass opacity", "Bronchial wall thickening; “tree-in-bud” in bronchopneumonia",
                        "Parapneumonic pleural effusion in some cases"],
        "ct_note": "Several diseases, including tuberculosis and some cancers, can look like pneumonia on CT.",
        "dataset_note": "In this project: community-acquired pneumonia (CAP) cases from the COVID-CT-MD dataset.",
    },
    "Tuberculosis": {
        "tagline": "Bacterial infection caused by Mycobacterium tuberculosis",
        "description": ("Tuberculosis (TB) is a bacterial infection that most often affects the lungs. It can stay inactive (latent) or cause active "
                        "disease, and it can spread to other organs."),
        "symptoms": ["Cough lasting more than two to three weeks", "Coughing up blood-stained sputum", "Fever and night sweats",
                     "Unintended weight loss", "Tiredness, chest pain"],
        "causes": ["Mycobacterium tuberculosis, spread through the air when a person with active lung TB coughs",
                   "Higher risk with HIV infection, malnutrition, diabetes, crowded living conditions or weak immunity"],
        "ct_features": ["Nodules and consolidation in the upper lobes and apical / posterior segments", "“Tree-in-bud” nodules (small airway spread)",
                        "Cavities (thick-walled air-filled holes)", "Fibrosis, scarring and volume loss in older disease",
                        "Enlarged lymph nodes, sometimes with a dark (necrotic) centre; miliary (tiny scattered) nodules in disseminated disease"],
        "ct_note": "Diagnosis requires microbiological tests (sputum smear, culture or molecular tests); imaging only supports the suspicion.",
        "dataset_note": "In this project: tuberculosis CT scans from the Mycobacterial CT Imaging Dataset (only 10 patients).",
    },
    "Lung Cancer": {
        "tagline": "Malignant tumour of the lung",
        "description": ("Lung cancer is a malignant (cancerous) growth that starts in the cells of the lung. The main groups are non-small-cell lung cancer "
                        "(which includes adenocarcinoma) and small-cell lung cancer."),
        "symptoms": ["Persistent or changing cough", "Coughing up blood", "Chest pain, hoarseness", "Shortness of breath",
                     "Unexplained weight loss and tiredness", "Repeated chest infections — early disease often causes no symptoms"],
        "causes": ["Tobacco smoking is the leading cause; second-hand smoke also raises risk", "Radon gas, asbestos and other workplace carcinogens",
                   "Air pollution and previous chest radiation", "Family history and genetic factors; it also occurs in people who never smoked"],
        "ct_features": ["Solid, part-solid or ground-glass nodule or mass", "Spiculated (spiky) or lobulated margins",
                        "Pleural tag or pleural retraction", "Cavitation in some tumours",
                        "Enlarged mediastinal / hilar lymph nodes, pleural effusion or collapsed lung (atelectasis) in advanced disease"],
        "ct_note": "A nodule on CT is not proof of cancer; tissue sampling (biopsy) and further imaging are needed for diagnosis and staging.",
        "dataset_note": "In this project: diagnostic CT scans of lung-cancer patients from the TCIA LungCT-Diagnosis collection.",
    },
    "Normal": {
        "tagline": "No lung disease pattern recognised",
        "description": ("A normal chest CT shows well-aerated lungs without focal abnormality. “Normal” here means the model did not recognise any of the four "
                        "disease patterns it was trained on — it does not prove that the lungs are healthy."),
        "symptoms": ["Usually none related to the lungs", "A person can still have symptoms from a condition the model does not cover"],
        "causes": ["Not applicable — no pulmonary disease pattern recognised"],
        "ct_features": ["Evenly dark (air-filled) lung tissue with fine, tapering blood vessels", "Thin-walled airways",
                        "Smooth pleura without effusion", "No nodules, masses, consolidation or ground-glass opacity"],
        "ct_note": "Early or subtle disease can be missed, and a single slice shows only a small part of the lungs.",
        "dataset_note": "In this project: normal cases from the COVID-CT-MD dataset.",
    },
}

CHEST_CT_BACKGROUND = [
    "Computed tomography (CT) uses X-rays and a computer to build cross-sectional pictures of the chest. It shows lung tissue, airways, "
    "blood vessels, lymph nodes and the pleura in much more detail than a plain chest X-ray.",
    "Radiologists read CT slices by looking at the density of the lung (air-filled, hazy, or solid), the pattern and location of abnormal areas, "
    "and signs such as nodules, cavities, fluid or enlarged lymph nodes. The same scan is normally reviewed together with symptoms, laboratory tests "
    "and the patient's history.",
    "Computer-assisted analysis tries to learn such visual patterns from labelled examples. It can support research and teaching, but it only sees the "
    "pixels of the slice it is given.",
]
