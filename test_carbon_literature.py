import unittest
from carbon_literature import evaluate_references, validate_gsd

class LiteratureTests(unittest.TestCase):
    def setUp(self):
        self.stats = [{"id": i, "pixels": 10000} for i in range(6)]
    def test_no_confirmation(self):
        d = evaluate_references(self.stats, 20)
        self.assertTrue(all(r["reference_kg_co2_year"] is None for r in d["rows"]))
        self.assertIsNone(d["total_reference_kg_co2_year"])
    def test_confirmed(self):
        d = evaluate_references(self.stats, 20, {"tree_confirmed": True, "grass_confirmed": True, "grass_area": 100, "crop_confirmed": True, "crop_type": "annual", "crop_area": 200})
        r = d["rows"]
        self.assertAlmostEqual(r[2]["reference_kg_co2_year"][0], 100*.059*44/12)
        self.assertAlmostEqual(r[4]["reference_kg_co2_year"][0], 400*.205*44/12)
        self.assertIsNone(r[3]["reference_kg_co2_year"])
        self.assertEqual(r[5]["reference_kg_co2_year"], [0,0])
        self.assertIsNone(d["total_reference_kg_co2_year"])
    def test_reject_invalid(self):
        for n in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError): validate_gsd(n, "verified_other")
        with self.assertRaises(ValueError): validate_gsd(5, "flair_original")
        with self.assertRaises(ValueError): evaluate_references(self.stats, 20, {"grass_confirmed": True, "grass_area": 99999})
    def test_apple(self):
        r = evaluate_references(self.stats, 20, {"crop_type":"apple", "crop_confirmed":True, "crop_area":100})["rows"][-1]
        self.assertAlmostEqual(r["reference_kg_co2_year"][0], 100*.043*44/12)
        self.assertIn("非淨固碳", r["pool"])

if __name__ == "__main__":
    unittest.main()
