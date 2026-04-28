import pandas as pd
import math


class RegressionEngine:
    """Handles the logic for finding the ideal functions."""

    def __init__(self, train_df, ideal_df):
        if train_df is None or ideal_df is None:
            raise ValueError("Training or Ideal data cannot be None")
        self.train_df = train_df
        self.ideal_df = ideal_df
        self.best_functions = {}

    def minimize_least_squares(self):
        """For each training column, find the ideal function that minimizes Sum of Squared Deviations."""

        train_cols = [col for col in self.train_df.columns if col.lower() != "x"]
        ideal_cols = [col for col in self.ideal_df.columns if col.lower() != "x"]
        for t_col in train_cols:
            lowest_error = float("inf")
            best_match = None

            for i_col in ideal_cols:
                squared_devs = (self.train_df[t_col] - self.ideal_df[i_col]) ** 2
                sum_error = squared_devs.sum()
                if sum_error < lowest_error:
                    lowest_error = sum_error
                    best_match = i_col

            # Compute max deviation ONLY for the winning function
            best_max_dev = abs(self.train_df[t_col] - self.ideal_df[best_match]).max()

            self.best_functions[t_col] = {
                "ideal_func": best_match,
                "error": lowest_error,
                "max_deviation": best_max_dev,
            }

            print(f"Matched Training '{t_col}' -> Ideal '{best_match}'")
        return self.best_functions


class TestMapper:
    """
    Maps test data points to one of the four chosen ideal functions,
    using the sqrt(2) deviation threshold criterion.
    """

    def __init__(self, test_df, best_functions, ideal_df):
        """
        Parameters
        ----------
        test_df : pd.DataFrame  — the test dataset (columns: x, y)
        best_functions : dict   — output of RegressionEngine.minimize_least_squares()
        ideal_df : pd.DataFrame — the full ideal functions dataset
        """


        self.test_df = test_df
        self.best_functions = best_functions
        self.ideal_df = ideal_df

    def map_data(self):
        """
        For each test point, attempt to assign it to one of the four ideal
        functions.  A point is accepted when its deviation from the ideal
        y-value does not exceed the training max-deviation scaled by sqrt(2).

        Returns
        -------
        pd.DataFrame with columns: x, y, delta_y, ideal_function
        """
	
        mapped_results = []
        for index, row in self.test_df.iterrows():
            x_val = row["x"]
            y_val = row["y"]
            for train_col, info in self.best_functions.items():
                ideal_col = info["ideal_func"]
                limit = info["max_deviation"] * math.sqrt(2)
                ideal_subset = self.ideal_df[self.ideal_df["x"] == x_val]
                if not ideal_subset.empty:
                    ideal_y = ideal_subset.iloc[0][ideal_col]
                    deviation = abs(y_val - ideal_y)
                    if deviation <= limit:
                        mapped_results.append(
                            {
                                "x": x_val,
                                "y": y_val,
                                "delta_y": deviation,
                                "ideal_function": ideal_col,
                            }
                        )
        return pd.DataFrame(mapped_results)