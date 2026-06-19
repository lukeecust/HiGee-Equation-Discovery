Please see the following comments for each file.

1. Data_Process.ipynb --- Process the raw dataset, calculate physical properties and dimensionless numbers, and update dataset.xlsx.

2. dataset.xlsx --- Workbook containing the original data, calculated physical-property data, and dimensionless-number data.

3. Properties.py --- Calculate physical properties and dimensionless numbers.

4. propertiesdata.xlsx --- Source workbook for fitted physical-property correlations used by Properties.py.

5. Feature_Selection.ipynb --- Perform feature-selection analysis.

6. Feature_Selection.py --- Helper module for Feature_Selection.ipynb.

7. Symbolic Regression.ipynb --- Main notebook for LLM-SR.

8. SR_LLM.py --- Helper module for the LLM-SR workflow.

9. SR_LLM_Analysis.py --- Helper module for LLM-SR result analysis.

10. RPB_CO2_Capture.txt --- Problem specification and evaluator template for LLM-SR-based RPB CO2 modeling.

11. LLM-SR/ --- Bundled LLM-SR dependency folder used by the active project.

12. SR_Baselines.ipynb --- Notebook for baseline symbolic-regression methods, including PySR, Operon, and QLattice.

13. SR_Baseline.py --- Helper module for baseline symbolic-regression.

14. logs/ --- Saved LLM-SR run outputs.

15. Figures/ --- Saved result figures generated from LLM-SR and baseline symbolic-regression methods.
