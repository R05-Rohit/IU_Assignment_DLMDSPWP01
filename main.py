from data_loader import TrainingDataLoader 
from processing import RegressionEngine, TestMapper
from visualization import Visualizer


def main():
    """
    Entry point.  Orchestrates loading, processing, database saving,
    and visualization for the DLMDSPWP01 assignment.
    """

    print("--- Starting Assignment Logic ---")

    # 1. Initialize Loader
    loader = TrainingDataLoader ()

    # 2. Load Data
    try:
        print("Loading Data...")
        train_df = loader.load_training_data("data")
        ideal_df = loader.load_ideal_functions("data")
        test_df = loader.load_csv("data/test.csv")
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load data. Check 'data' folder. {e}")
        return

    # 3. Process: Find Best Matches
    print("Computing Least Squares...")
    engine = RegressionEngine(train_df, ideal_df)
    best_funcs = engine.minimize_least_squares()

    # 4. Map Test Data
    print("Mapping Test Data...")
    mapper = TestMapper(test_df, best_funcs, ideal_df)
    results_df = mapper.map_data()

    # 5. Save Results to SQL (Requirement)
    print("Saving to Database...")
    loader.save_to_sql(train_df, "training_data")
    loader.save_to_sql(ideal_df, "ideal_functions")
    loader.save_to_sql(results_df, "test_results")

    # 6. Visualize (Requirement)
    print("Visualizing...")
    vis = Visualizer(train_df, ideal_df, best_funcs, results_df)
    vis.create_plots()

    print(
        "--- Done. Results saved to assignment.db and assignment_visualization.html ---"
    )


if __name__ == "__main__":
    main()