# Rerun the five butterfly forecasts

Open `butterfly-forecast.ipynb` in JupyterLab for formatted equations, Python steps and the saved results. Open `preview.html` in a browser for an offline copy with typeset equations and figures.

## Install and run

1. Unzip the archive and open a terminal in the `butterfly-forecast-sp01` folder.
2. Use Python 3.11 or 3.12. The saved execution used Python 3.12.

   ```sh
   python -m venv .venv
   ```

3. Activate the environment. On macOS or Linux, run `source .venv/bin/activate`. On Windows PowerShell, run `.venv\Scripts\Activate.ps1`.
4. Install the dependencies and open the notebook.

   ```sh
   python -m pip install -r requirements.txt
   python -m jupyterlab butterfly-forecast.ipynb
   ```

5. In JupyterLab, use **Run → Run All Cells**. The notebook reads the included `data/` folder from your disk and writes forecasts, errors and a chart to `notebook-output/`. You can change `DATA_DIR` in the loading cell to an absolute path if you move the data.

Installing dependencies normally requires package access. Once installed, the notebook and its data work offline.

## Files

| File | Contents |
|---|---|
| `butterfly-forecast.ipynb` | Executed notebook with equations, data loading, fitting and scoring |
| `preview.html` | Read-only copy with offline equation graphics |
| `models.py` | Implementation of the five models and shared environmental features |
| `run.py` | Local data loader, benchmark, scoring and plotting |
| `data/sites.csv` | The 1,000 site coordinates |
| `data/environment.csv.gz` | Twelve monthly anomalies per site-year |
| `data/species/sp01.csv.gz` | Observed and latent abundance for the fitted species |
| `data/metadata.json` | Original simulation provenance and checksums |

The archive includes the local data required to rerun `sp01`. The original manifest covers all 50 species. The remaining species and R generator are available in the [UKBMS simulations reference dataset](https://github.com/childs-group-research/uk-bms-simulations/tree/simulation/phylogenetic-environment-reference/simulation/examples/phylogenetic-environment-50).

To rerun from the command line, choose an output directory that does not already exist.

```sh
python run.py --reference data --species sp01 --output command-line-output
```
