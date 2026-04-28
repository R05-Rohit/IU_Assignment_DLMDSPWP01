import pandas as pd
import sqlalchemy as db
import os

# --- 1. User Defined Exception ---
class CustomDataError(Exception):
    """Custom exception raised when a loaded CSV file is empty or invalid."""
    pass


# --- 2. The Main Class ---
class DataLoader:
    """Base class for loading CSV data into a SQLite database."""

    def __init__(self, db_name="assignment.db"):
        """Initialize the database engine and connection."""
        self.engine = db.create_engine(f"sqlite:///{db_name}")
        self.connection = self.engine.connect()

    def load_csv(self, file_path):
        """Load a CSV file and return a DataFrame, or None on failure."""
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            df = pd.read_csv(file_path)
            if df.empty:
                raise CustomDataError(f"File {file_path} is empty!")
            return df
        except CustomDataError as e:
            print(f"Custom Data Error: {e}")
            return None
        except Exception as e:
            print(f"General Error reading {file_path}: {e}")
            return None

    def save_to_sql(self, df, table_name):
        """Save a DataFrame to a named SQL table."""
        try:
            if df is not None:
                df.to_sql(table_name, con=self.connection,
                          if_exists="replace", index=False)
                print(f"Saved table '{table_name}' to database.")
            else:
                print(f"Skipping '{table_name}' — data is None.")
        except Exception as e:
            print(f"Error saving to SQL: {e}")


class TrainingDataLoader(DataLoader):
    """Subclass of DataLoader specialised for training and ideal CSV files."""

    def load_training_data(self, data_folder):
        """Load the training dataset from the data folder."""
        return self.load_csv(os.path.join(data_folder, "train.csv"))

    def load_ideal_functions(self, data_folder):
        """Load the 50 ideal functions dataset from the data folder."""
        return self.load_csv(os.path.join(data_folder, "ideal.csv"))