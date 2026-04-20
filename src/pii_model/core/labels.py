"""Label registry and canonical alias handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

ENTITY_ALIASES: Dict[str, List[str]] = {
    "FIRSTNAME": ["GIVENNAME", "NAME", "NAME_STUDENT", "FIRST_NAME", "GIVEN_NAME"],
    "LASTNAME": ["SURNAME", "FAMILY_NAME", "LAST_NAME", "FAMILYNAME"],
    "PHONENUMBER": ["TELEPHONENUM", "PHONE", "PHONE_NUM", "TEL", "TELEPHONE"],
    "EMAIL": ["MAIL", "EMAILADDRESS", "E_MAIL", "EMAIL_ADDRESS"],
    "IP": ["IPADDRESS", "IP_ADDRESS"],
    "IPV4": ["IP4", "IPV4ADDRESS"],
    "IPV6": ["IP6", "IPV6ADDRESS"],
    "MAC": ["MACADDRESS", "MAC_ADDRESS"],
    "URL": ["WEBSITELINK", "URL_PERSONAL", "WEBSITE", "WEBADDRESS"],
    "NEARBYGPSCOORDINATE": [
        "LATLONG",
        "GEOLOCATION",
        "GPS",
        "COORDINATES",
        "GPS_COORDINATE",
    ],
    "ZIPCODE": ["ZIP_CODE", "POSTALCODE", "POSTAL_CODE", "ZIP"],
    "STREET": ["STREETADDRESS", "STREET_ADDRESS", "ADDRESS"],
    "ADDRESS_HOUSE": ["HOUSE", "HOUSE_NUMBER", "HNO", "FLAT", "PLOT"],
    "ADDRESS_BUILDING": ["BUILDING", "APARTMENT", "SOCIETY"],
    "ADDRESS_STREET": ["STREET", "STREETADDRESS", "ROAD", "LANE", "GALI", "MARG"],
    "ADDRESS_LANDMARK": ["LANDMARK", "NEAR", "OPPOSITE", "BEHIND"],
    "ADDRESS_LOCALITY": ["LOCALITY", "AREA", "COLONY", "MOHALLA", "SECTOR"],
    "ADDRESS_CITY": ["CITY", "TOWN"],
    "ADDRESS_DISTRICT": ["DISTRICT", "TEHSIL"],
    "ADDRESS_STATE": ["STATE", "UT"],
    "ADDRESS_PIN": ["ZIPCODE", "ZIP", "PIN", "POSTALCODE"],
    "BUILDINGNUMBER": ["BUILDINGNUM", "BUILDING_NUMBER", "BUILDING_NUM"],
    "SSN": ["SOCIALNUM", "ID_NUM", "SOCIAL_SECURITY", "SOCIALSECURITY", "SSN_NUMBER"],
    "ACCOUNTNUMBER": ["BANKACCOUNT", "ACCOUNT_NUMBER", "BANK_ACCOUNT", "ACCOUNTNUM"],
    "CREDITCARDNUMBER": ["CREDITCARD", "CREDIT_CARD", "CC_NUMBER", "CARDNUMBER"],
    "IBAN": ["IBANCODE", "IBAN_CODE"],
    "USERNAME": ["USER_NAME", "USERID", "USER_ID"],
    "PASSWORD": ["PASSWD", "PASS_WORD"],
    "DOB": ["DATE_OF_BIRTH", "BIRTHDATE", "BIRTH_DATE", "DATEOFBIRTH"],
    "COMPANYNAME": ["COMPANY", "COMPANY_NAME", "ORGANIZATION", "ORG"],
    "JOBTITLE": ["JOB_TITLE", "OCCUPATION", "JOB"],
    "PII": ["PRIVATE", "SENSITIVE", "PERSONAL"],
}

ALIAS_TO_CANONICAL: Dict[str, str] = {}
for canonical, aliases in ENTITY_ALIASES.items():
    ALIAS_TO_CANONICAL[canonical] = canonical
    for alias in aliases:
        ALIAS_TO_CANONICAL[alias] = canonical


def normalize_entity(entity: str) -> str:
    return ALIAS_TO_CANONICAL.get(entity, entity)


def normalize_label(label: str | int) -> str | int:
    if label in ("O", -100):
        return label
    if isinstance(label, str) and (label.startswith("B-") or label.startswith("I-")):
        prefix = label[:2]
        return f"{prefix}{normalize_entity(label[2:])}"
    return label


@dataclass
class LabelRegistry:
    entities: List[str]

    def __post_init__(self) -> None:
        self.label_list = ["O"]
        for entity in self.entities:
            self.label_list.append(f"B-{entity}")
            self.label_list.append(f"I-{entity}")
        self.label2id = {label: idx for idx, label in enumerate(self.label_list)}
        self.id2label = {idx: label for idx, label in enumerate(self.label_list)}
        self.num_labels = len(self.label_list)

    label_list: List[str] = None  # type: ignore[assignment]
    label2id: Dict[str, int] = None  # type: ignore[assignment]
    id2label: Dict[int, str] = None  # type: ignore[assignment]
    num_labels: int = 0

    def map_label_string_to_id(self, source_label: str) -> int:
        if source_label == "O":
            return self.label2id["O"]
        parts = source_label.split("-", 1)
        if len(parts) != 2:
            return self.label2id["O"]
        prefix, entity = parts
        entity = normalize_entity(entity)
        mapped = f"{prefix}-{entity}"
        return self.label2id.get(mapped, self.label2id["O"])

    def build_model_label_list(self, id2label: Dict) -> List[str]:
        labels = []
        for idx in range(len(id2label)):
            if idx in id2label:
                labels.append(id2label[idx])
            elif str(idx) in id2label:
                labels.append(id2label[str(idx)])
            else:
                labels.append(f"LABEL_{idx}")
        return labels

    def find_matching_label(
        self, dataset_label: str, model_label2id: Dict[str, int]
    ) -> Optional[str]:
        if dataset_label in model_label2id:
            return dataset_label
        if dataset_label == "O":
            for candidate in ("O", "LABEL_0", "OUTSIDE"):
                if candidate in model_label2id:
                    return candidate
            return None
        if not (dataset_label.startswith("B-") or dataset_label.startswith("I-")):
            return None

        prefix = dataset_label[:2]
        canonical = normalize_entity(dataset_label[2:])
        candidates = [canonical, *ENTITY_ALIASES.get(canonical, [])]
        for candidate in candidates:
            full_label = f"{prefix}{candidate}"
            if full_label in model_label2id:
                return full_label
        return None

    def map_label_to_model_id(
        self, dataset_label: str, model_label2id: Dict[str, int]
    ) -> int:
        matching_label = self.find_matching_label(dataset_label, model_label2id)
        if matching_label is not None:
            return model_label2id[matching_label]
        return model_label2id.get("O", model_label2id.get("LABEL_0", 0))
