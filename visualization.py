from bokeh.plotting import figure, output_file, show
from bokeh.layouts import gridplot
from bokeh.models import ColumnDataSource

class Visualizer:
    def __init__(self, train_df, ideal_df, best_funcs, test_results):
        self.train_df = train_df
        self.ideal_df = ideal_df
        self.best_funcs = best_funcs  
        self.test_results = test_results

    def create_plots(self):
        output_file("assignment_visualization.html")
        plots = []
        print("Generating Bokeh Plots...")

        for train_col, info in self.best_funcs.items():
            ideal_col = info["ideal_func"]
            p = figure(
                title=f"Train '{train_col}' vs Ideal '{ideal_col}'",
                x_axis_label="x",
                y_axis_label="y",
                width=400,
                height=400,
            )

            p.scatter(
                self.train_df["x"],
                self.train_df[train_col],
                size=6,
                color="red",
                alpha=0.6,
                legend_label="Training Data",
            )

            p.line(
                self.ideal_df["x"],
                self.ideal_df[ideal_col],
                color="blue",
                line_width=2,
                legend_label="Ideal Function",
            )

            if not self.test_results.empty:
                subset = self.test_results[
                    self.test_results["ideal_function"] == ideal_col
                ]
                if not subset.empty:
                    p.scatter(
                        subset["x"],
                        subset["y"],
                        size=8,
                        color="green",
                        marker="triangle",
                        legend_label="Mapped Test",
                    )

            p.legend.location = "top_left"
            plots.append(p)

        grid = gridplot([[plots[0], plots[1]], [plots[2], plots[3]]])
        show(grid)