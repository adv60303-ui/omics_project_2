import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MISSING = "missing"
CONDITIONS = {"baseline", "treatment", "recovery", "control", MISSING}


class CatalogueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = pd.read_csv(ROOT / "data/metadata/samples.tsv", sep="\t", dtype=str)
        cls.virome = pd.read_csv(ROOT / "data/metadata/virome_samples.tsv", sep="\t", dtype=str)
        cls.excluded = pd.read_csv(ROOT / "data/metadata/samples_excluded.tsv", sep="\t", dtype=str)
        cls.studies = pd.read_csv(ROOT / "data/metadata/studies.tsv", sep="\t", dtype=str)
        cls.overlap = pd.read_csv(ROOT / "results/sample_overlap.tsv", sep="\t", dtype=str)

    def test_required_columns(self):
        required = {
            "study_id", "run_accession", "sample_accession", "subject_id", "sampling_day",
            "antibiotic", "treatment_start", "treatment_end", "condition",
            "sequencing_platform", "read_length", "sequencing_depth", "fastq_url",
        }
        self.assertTrue(required <= set(self.samples.columns))
        self.assertTrue(required <= set(self.virome.columns))

    def test_conditions_and_missing_token(self):
        self.assertTrue(set(self.samples["condition"]) <= CONDITIONS)
        self.assertTrue((self.samples["treatment_start"] == MISSING).all())
        self.assertTrue((self.samples["treatment_end"] == MISSING).all())
        self.assertFalse(self.samples["subject_id"].isna().any())

    def test_primary_is_longitudinal_shotgun(self):
        self.assertFalse(self.samples["run_accession"].duplicated().any())
        days = self.samples[self.samples["sampling_day"] != MISSING]
        counts = days.groupby(["study_id", "subject_id"])["sampling_day"].nunique()
        self.assertTrue((counts >= 2).all())

    def test_excluded_assays_stay_out(self):
        self.assertTrue(self.excluded["exclusion_reason"].str.contains("AMPLICON|RNA-SEQ|whole_genome").any())
        self.assertFalse(self.samples["study_id"].eq("PRJNA715245").any())

    def test_virome_is_separate(self):
        self.assertFalse(set(self.samples["run_accession"]) & set(self.virome["run_accession"]))
        self.assertTrue((self.virome["study_id"] == "PrediRes_virome").any())

    def test_overlap_labels(self):
        allowed = {
            "Processed by the original study",
            "Not processed",
            "Unresolved because of missing identifiers",
        }
        self.assertTrue(set(self.overlap["overlap_status"]) <= allowed)
        self.assertTrue((self.overlap["spacerdb_hq_status"] == "unresolved").all())


if __name__ == "__main__":
    unittest.main()
