import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.streaming import calculate_streaming_ctr
from src.streaming import calculate_category_ctr

class TestStreamingCTR(unittest.TestCase):
    def test_zero_impressions(self) -> None:
        with TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "empty_impressions.csv"

            csv_path.write_text("ad_category,clicked\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "no impressions"):
                calculate_streaming_ctr(csv_path, chunk_size=100),

    def test_ctr_missing(self) -> None:
        csv_path = Path(__file__).resolve().parent / "data" / "category_ctr.csv"

        results = calculate_category_ctr(csv_path, chunk_size=100)

        self.assertEqual(len(results), 4)
        self.assertTrue(all(len(values) == 3 for values in results.values()))

        print(results)

    
    def test_invalid_clicked_label(self) -> None:
        csv_path = (
            Path(__file__).resolve().parent
            / "data"
            / "invalid_clicked.csv"
        )

        with self.assertRaisesRegex(ValueError, "Invalid clicked"):
            calculate_streaming_ctr(csv_path, chunk_size=2)

        print("ok")




if __name__ == "__main__":
    unittest.main()

    
