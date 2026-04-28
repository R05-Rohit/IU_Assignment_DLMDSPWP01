import pandas as pd
import unittest
from data_loader import DataLoader, TrainingDataLoader, CustomDataError
from processing import RegressionEngine, TestMapper

class TestDataLoader(unittest.TestCase):
    """Unit tests for DataLoader and TrainingDataLoader."""

    def test_missing_file_returns_none(self):
        """load_csv must return None when the file does not exist."""
        loader = DataLoader()
        result = loader.load_csv("nonexistent_file.csv")
        self.assertIsNone(result)

    def test_inheritance(self):
        """TrainingDataLoader must be a subclass of DataLoader."""
        self.assertTrue(issubclass(TrainingDataLoader, DataLoader))


class TestTestMapper(unittest.TestCase):
    """Unit tests for the TestMapper class."""

    def setUp(self):
        self.train = pd.DataFrame({"x": [1, 2], "y1": [10, 20]})
        self.ideal = pd.DataFrame({"x": [1, 2], "y5": [10.1, 20.1],
                                   "y9": [100, 200]})
        engine = RegressionEngine(self.train, self.ideal)
        self.best_funcs = engine.minimize_least_squares()

    def test_mapping_within_threshold(self):
        """A test point very close to the ideal should be mapped."""
        test = pd.DataFrame({"x": [1], "y": [10.05]})
        mapper = TestMapper(test, self.best_funcs, self.ideal)
        result = mapper.map_data()
        self.assertFalse(result.empty)

    def test_mapping_outside_threshold(self):
        """A test point far from every ideal function should not be mapped."""
        test = pd.DataFrame({"x": [1], "y": [999]})
        mapper = TestMapper(test, self.best_funcs, self.ideal)
        result = mapper.map_data()
        self.assertTrue(result.empty)

class TestRegression(unittest.TestCase):
    """
    Unit tests for the RegressionEngine class.
    """

    def setUp(self):
        self.train = pd.DataFrame({"x": [1, 2], "y1": [10, 20]})

        self.ideal = pd.DataFrame({"x": [1, 2], "y5": [10.1, 20.1], "y9": [100, 200]})

    def test_least_squares(self):
        """Test if the engine correctly picks y5 as the match for y1"""
        engine = RegressionEngine(self.train, self.ideal)
        result = engine.minimize_least_squares()
        self.assertEqual(result["y1"]["ideal_func"], "y5")
        print("\nTest 1 (Logic): SUCCESS - Correctly identified ideal function.")

    def test_empty_input(self):
        """Test if it handles missing data gracefully"""
        with self.assertRaises(Exception):
            RegressionEngine(None, None)
        print("Test 2 (Exception): SUCCESS - Handled empty input.")

if __name__ == "__main__":
    unittest.main()