import unittest

from pii_model.pipelines.address_postprocess import (
    filter_address_spans,
    group_address_spans,
    is_known_city,
    split_mixed_script_spans,
    validate_zipcode,
)


class AddressPostprocessTest(unittest.TestCase):
    def test_validate_zipcode_accepts_indian_pin(self):
        self.assertTrue(validate_zipcode("560001"))
        self.assertFalse(validate_zipcode("056001"))
        self.assertFalse(validate_zipcode("ABC123"))

    def test_is_known_city_matches_exact_name(self):
        self.assertTrue(is_known_city("Bengaluru"))
        self.assertTrue(is_known_city("new delhi"))
        self.assertFalse(is_known_city("Apollo Hospital"))

    def test_split_mixed_script_spans_detects_mixed(self):
        self.assertEqual(split_mixed_script_spans("गांधी Nagar"), "mixed")
        self.assertEqual(split_mixed_script_spans("गांधी नगर"), "devanagari")
        self.assertEqual(split_mixed_script_spans("MG Road"), "latin")

    def test_filter_address_spans_keeps_anchor_and_locator(self):
        predictions = [
            ("Flat", "B-ADDRESS_BUILDING", True, 0.9),
            ("4B", "I-ADDRESS_BUILDING", True, 0.9),
            ("Koramangala", "B-ADDRESS_LOCALITY", True, 0.95),
            ("Bengaluru", "B-ADDRESS_CITY", True, 0.96),
        ]
        grouped = group_address_spans(predictions)
        filtered = filter_address_spans(grouped)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["text"], "Flat 4B Koramangala Bengaluru")

    def test_filter_address_spans_drops_city_only_mentions(self):
        predictions = [
            ("Mumbai", "B-CITY", True, 0.98),
        ]
        grouped = group_address_spans(predictions)
        filtered = filter_address_spans(grouped)
        self.assertEqual(filtered, [])


if __name__ == "__main__":
    unittest.main()
