# Lab 06 - Basic Data Visualization

## Objectives
- Understand basic data visualization.
- Use Matplotlib to create plots and charts.
- Create line plots, bar charts, and histograms.
- Interpret basic visualizations.

## Environment
- OS: Ubuntu 24.04
- Python: 3.12.3
- Matplotlib: 3.9.2
- NumPy: 2.1.1
- Virtual environment: `~/mlenv`
- Backend: Matplotlib Agg (non-interactive)

## Task 1 - Line Plot
- Created X and Y coordinate lists.
- Generated a line plot using `plt.plot()`.
- Added X-axis and Y-axis labels.
- Added a title and legend.
- Saved the figure as `line.png`.
- Verified the PNG image format.

Evidence: `Task-01-Line-Plot/evidence/`

## Task 2 - Bar Chart
- Created four categories: A, B, C, and D.
- Used values: 4, 7, 1, and 8.
- Generated a bar chart using `plt.bar()`.
- Added axis labels and a title.
- Saved the figure as `bar.png`.
- Verified the PNG image format.

Evidence: `Task-02-Bar-Chart/evidence/`

## Task 3 - Histogram
- Generated 1,000 normally distributed random values using NumPy.
- Used random seed 42 for reproducible results.
- Created a histogram using `plt.hist()`.
- Configured 30 bins.
- Added axis labels and a title.
- Saved the figure as `hist.png`.
- Verified the PNG image format.

Evidence: `Task-03-Histogram/evidence/`

## Generated Files
- `line.png` - Line plot
- `bar.png` - Bar chart
- `hist.png` - Histogram
- `plots.py` - Complete Python visualization script

## Execution
Activate the virtual environment and run:

```bash
source ~/mlenv/bin/activate
cd ~/Artificial-intelligence/Lab-06-Basic-Data-Visualization
python plots.py
```

## Conclusion
Successfully created and saved three basic visualizations using Matplotlib: a line plot, a bar chart, and a histogram. All figures were generated using the non-interactive Agg backend.
