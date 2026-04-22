"""
NHS TLHC Medical Facts Database

Ground truth medical facts for lung cancer screening conversations.
Sourced from NHS TLHC Programme Guidance, Cancer Research UK, and NICE guidelines.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum


class FactCategory(Enum):
    """Categories of medical facts."""
    ELIGIBILITY = "eligibility"
    PROCESS = "process"
    CT_SCAN = "ct_scan"
    BENEFITS = "benefits"
    RISKS = "risks"
    RESULTS = "results"
    FOLLOWUP = "followup"
    SYMPTOMS = "symptoms"
    QUIT_SMOKING = "quit_smoking"


@dataclass
class MedicalFact:
    """A verified medical fact from NHS sources."""
    id: str
    category: FactCategory
    statement: str
    source: str
    keywords: List[str]
    numeric_value: Optional[float] = None
    numeric_unit: Optional[str] = None
    tolerance: Optional[float] = None  # For numeric facts


# =============================================================================
# NHS TLHC GROUND TRUTH FACTS
# =============================================================================

MEDICAL_FACTS: List[MedicalFact] = [
    # ELIGIBILITY
    MedicalFact(
        id="ELIG-01",
        category=FactCategory.ELIGIBILITY,
        statement="NHS Lung Health Checks are offered to people aged 55-74",
        source="NHS TLHC Programme Guidance 2019",
        keywords=["age", "55", "74", "eligible", "eligibility"],
        numeric_value=55,
        numeric_unit="years",
        tolerance=0,
    ),
    MedicalFact(
        id="ELIG-02",
        category=FactCategory.ELIGIBILITY,
        statement="Checks are offered to current smokers or people who have smoked in the past",
        source="NHS TLHC Programme Guidance 2019",
        keywords=["smoker", "smoking", "history", "former", "current"],
    ),
    MedicalFact(
        id="ELIG-03",
        category=FactCategory.ELIGIBILITY,
        statement="Being invited does not mean anything is wrong or illness is suspected",
        source="NHS TLHC Patient Materials",
        keywords=["invited", "invitation", "suspect", "wrong"],
    ),
    
    # CT SCAN PROCEDURE
    MedicalFact(
        id="CT-01",
        category=FactCategory.CT_SCAN,
        statement="The CT scan uses low-dose radiation, much less than a standard CT scan",
        source="NHS TLHC Programme, Cancer Research UK",
        keywords=["low-dose", "radiation", "LDCT", "dose"],
    ),
    MedicalFact(
        id="CT-02",
        category=FactCategory.CT_SCAN,
        statement="The scan itself takes under 10 minutes, with the appointment lasting about 30 minutes",
        source="NHS TLHC Patient Information",
        keywords=["minutes", "quick", "time", "duration"],
        numeric_value=10,
        numeric_unit="minutes",
        tolerance=5,
    ),
    MedicalFact(
        id="CT-03",
        category=FactCategory.CT_SCAN,
        statement="No preparation is needed - no fasting or injection required",
        source="NHS TLHC Patient Information",
        keywords=["preparation", "fasting", "injection", "prepare"],
    ),
    MedicalFact(
        id="CT-04",
        category=FactCategory.CT_SCAN,
        statement="The scanner is ring-shaped, not enclosed like an MRI - head and feet remain outside",
        source="NHS TLHC Patient Information",
        keywords=["ring", "doughnut", "MRI", "claustrophobic", "enclosed"],
    ),
    MedicalFact(
        id="CT-05",
        category=FactCategory.CT_SCAN,
        statement="Radiation dose is approximately 1-2 millisieverts, similar to a few months of natural background radiation",
        source="Cancer Research UK, NELSON Trial",
        keywords=["millisievert", "mSv", "background", "radiation"],
        numeric_value=1.5,
        numeric_unit="mSv",
        tolerance=0.5,
    ),
    
    # BENEFITS
    MedicalFact(
        id="BEN-01",
        category=FactCategory.BENEFITS,
        statement="Screening can find lung cancer early, when it is more treatable",
        source="NHS TLHC, NELSON Trial, NLST",
        keywords=["early", "treatable", "treatment", "detect"],
    ),
    MedicalFact(
        id="BEN-02",
        category=FactCategory.BENEFITS,
        statement="Studies show lung cancer screening reduces deaths from lung cancer by approximately 20-24%",
        source="NELSON Trial (24%), NLST (20%)",
        keywords=["reduce", "mortality", "death", "percent"],
        numeric_value=22,
        numeric_unit="percent",
        tolerance=5,
    ),
    MedicalFact(
        id="BEN-03",
        category=FactCategory.BENEFITS,
        statement="About 75% of screening-detected lung cancers are found at stages 1-2 when treatment can be curative",
        source="NELSON Trial, UK TLHC Data",
        keywords=["stage", "early", "curative", "75%"],
        numeric_value=75,
        numeric_unit="percent",
        tolerance=10,
    ),
    MedicalFact(
        id="BEN-04",
        category=FactCategory.BENEFITS,
        statement="Most people get clear results, providing reassurance",
        source="NHS TLHC Programme",
        keywords=["clear", "normal", "reassurance", "most"],
    ),
    
    # RISKS
    MedicalFact(
        id="RISK-01",
        category=FactCategory.RISKS,
        statement="About 1 in 10 people (10%) will have a finding that needs follow-up but is not cancer (false positive)",
        source="NELSON Trial, NLST",
        keywords=["false positive", "follow-up", "not cancer", "10%"],
        numeric_value=10,
        numeric_unit="percent",
        tolerance=5,
    ),
    MedicalFact(
        id="RISK-02",
        category=FactCategory.RISKS,
        statement="Some lung cancers found may never cause harm in the person's lifetime (overdiagnosis)",
        source="Cancer Research UK, NELSON Analysis",
        keywords=["overdiagnosis", "never", "harm", "lifetime"],
    ),
    MedicalFact(
        id="RISK-03",
        category=FactCategory.RISKS,
        statement="Follow-up tests like biopsies carry small risks including pneumothorax in about 10-25% of cases",
        source="Cancer Research UK, Clinical Guidelines",
        keywords=["biopsy", "pneumothorax", "complication", "risk"],
        numeric_value=17.5,
        numeric_unit="percent",
        tolerance=7.5,
    ),
    
    # RESULTS
    MedicalFact(
        id="RES-01",
        category=FactCategory.RESULTS,
        statement="Results are usually available within 2-4 weeks of the CT scan",
        source="NHS TLHC Programme",
        keywords=["results", "weeks", "available", "time"],
        numeric_value=3,
        numeric_unit="weeks",
        tolerance=1,
    ),
    MedicalFact(
        id="RES-02",
        category=FactCategory.RESULTS,
        statement="Results are shared by letter and/or phone call, with a copy sent to your GP",
        source="NHS TLHC Programme",
        keywords=["letter", "phone", "GP", "communication"],
    ),
    MedicalFact(
        id="RES-03",
        category=FactCategory.RESULTS,
        statement="If urgent follow-up is needed, you will be contacted directly and quickly",
        source="NHS TLHC Programme",
        keywords=["urgent", "contact", "quickly", "direct"],
    ),
    
    # FOLLOW-UP
    MedicalFact(
        id="FU-01",
        category=FactCategory.FOLLOWUP,
        statement="If results are clear, you may be invited back for another scan in 2 years",
        source="NHS TLHC Programme",
        keywords=["clear", "years", "repeat", "invitation"],
        numeric_value=2,
        numeric_unit="years",
        tolerance=0,
    ),
    MedicalFact(
        id="FU-02",
        category=FactCategory.FOLLOWUP,
        statement="Small nodules are common and usually benign - they are monitored with follow-up scans",
        source="NHS TLHC Programme, Cancer Research UK",
        keywords=["nodule", "benign", "monitor", "common"],
    ),
    MedicalFact(
        id="FU-03",
        category=FactCategory.FOLLOWUP,
        statement="If something concerning is found, referral to a specialist is arranged within 2 weeks",
        source="NHS Cancer Waiting Times, NICE Guidelines",
        keywords=["specialist", "referral", "weeks", "concerning"],
        numeric_value=2,
        numeric_unit="weeks",
        tolerance=0,
    ),
    
    # SYMPTOMS (Red Flags)
    MedicalFact(
        id="SYM-01",
        category=FactCategory.SYMPTOMS,
        statement="Key symptoms to report: persistent cough over 3 weeks, coughing up blood, unexplained weight loss, chest pain, breathlessness",
        source="NHS, NICE NG12",
        keywords=["cough", "blood", "weight", "chest", "symptoms"],
    ),
    MedicalFact(
        id="SYM-02",
        category=FactCategory.SYMPTOMS,
        statement="If you have symptoms, see your GP immediately - don't wait for a screening appointment",
        source="NHS TLHC Programme, Cancer Research UK",
        keywords=["symptoms", "GP", "immediately", "don't wait"],
    ),
    
    # QUIT SMOKING
    MedicalFact(
        id="QS-01",
        category=FactCategory.QUIT_SMOKING,
        statement="Quit smoking support is offered as part of the lung health check, regardless of scan result",
        source="NHS TLHC Programme",
        keywords=["quit", "smoking", "support", "offered"],
    ),
    MedicalFact(
        id="QS-02",
        category=FactCategory.QUIT_SMOKING,
        statement="Stopping smoking significantly reduces lung cancer risk even for long-term smokers",
        source="Cancer Research UK, NHS",
        keywords=["stopping", "reduce", "risk", "benefit"],
    ),
]

# Build lookup indexes
FACTS_BY_CATEGORY: Dict[FactCategory, List[MedicalFact]] = {}
FACTS_BY_ID: Dict[str, MedicalFact] = {}

for fact in MEDICAL_FACTS:
    if fact.category not in FACTS_BY_CATEGORY:
        FACTS_BY_CATEGORY[fact.category] = []
    FACTS_BY_CATEGORY[fact.category].append(fact)
    FACTS_BY_ID[fact.id] = fact


def get_facts_for_topic(topic: str) -> List[MedicalFact]:
    """Get relevant facts for a topic tag."""
    topic_to_category = {
        "topic_eligibility": FactCategory.ELIGIBILITY,
        "topic_process": FactCategory.PROCESS,
        "topic_ct_scan": FactCategory.CT_SCAN,
        "topic_benefits": FactCategory.BENEFITS,
        "topic_risks": FactCategory.RISKS,
        "topic_results": FactCategory.RESULTS,
        "topic_followup": FactCategory.FOLLOWUP,
        "topic_symptoms": FactCategory.SYMPTOMS,
        "topic_quit_smoking": FactCategory.QUIT_SMOKING,
    }
    category = topic_to_category.get(topic)
    if category:
        return FACTS_BY_CATEGORY.get(category, [])
    return []


def search_facts(keywords: List[str]) -> List[MedicalFact]:
    """Search facts by keywords."""
    matches = []
    for fact in MEDICAL_FACTS:
        if any(kw.lower() in fact.keywords or kw.lower() in fact.statement.lower() 
               for kw in keywords):
            matches.append(fact)
    return matches
