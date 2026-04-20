"""Synthetic augmentation helpers keyed by entity type."""

from __future__ import annotations

import random
from typing import Callable, Dict, Iterable, List

from faker import Faker

fake = Faker()

FAKER_PROVIDERS: Dict[str, Callable[[], str]] = {
    "FIRSTNAME": fake.first_name,
    "LASTNAME": fake.last_name,
    "EMAIL": fake.email,
    "PHONEIMEI": lambda: fake.numerify("###############"),
    "VEHICLEVIN": fake.vin,
    "GENDER": lambda: random.choice(
        ["Male", "Female", "Non-binary", "Other", "M", "F"]
    ),
    "DOB": lambda: fake.date_of_birth().strftime("%Y-%m-%d"),
    "STREET": fake.street_name,
    "CITY": fake.city,
    "JOBTITLE": fake.job,
    "IPV4": fake.ipv4,
    "IPV6": fake.ipv6,
    "USERAGENT": fake.user_agent,
    "PASSWORD": fake.password,
    "ACCOUNTNUMBER": fake.iban,
    "BITCOINADDRESS": lambda: fake.bothify(
        text="?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#"
    ),
    "ETHEREUMADDRESS": lambda: (
        "0x" + fake.hexify(text="^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
    ),
    "IP": fake.ipv4,
    "URL": fake.url,
    "IBAN": fake.iban,
    "LITECOINADDRESS": lambda: fake.bothify(
        text="?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#?#"
    ),
    "CREDITCARDNUMBER": fake.credit_card_number,
    "DATE": lambda: fake.date(pattern="%d-%m-%Y"),
    "MASKEDNUMBER": lambda: fake.numerify("**** **** **** ####"),
    "NEARBYGPSCOORDINATE": lambda: f"{fake.latitude()}, {fake.longitude()}",
    "PHONENUMBER": fake.phone_number,
    "MAC": fake.mac_address,
    "COMPANYNAME": fake.company,
    "USERNAME": fake.user_name,
    "SSN": fake.ssn,
}


def augment_tokens(
    tokens: Iterable[str],
    labels: Iterable[str],
    providers: Dict[str, Callable[[], str]] | None = None,
    augmentation_probability: float = 0.0,
) -> List[str]:
    providers = providers or FAKER_PROVIDERS
    tokens_list = list(tokens)
    labels_list = list(labels)
    idx = 0
    while idx < len(labels_list):
        label = labels_list[idx]
        if not label.startswith("B-"):
            idx += 1
            continue
        entity = label.split("-", 1)[1]
        segment = [idx]
        cursor = idx + 1
        while cursor < len(labels_list) and labels_list[cursor] == f"I-{entity}":
            segment.append(cursor)
            cursor += 1
        if random.random() < augmentation_probability and entity in providers:
            tokens_list[idx] = providers[entity]()
            for segment_idx in segment[1:]:
                tokens_list[segment_idx] = ""
        idx = cursor
    return tokens_list
