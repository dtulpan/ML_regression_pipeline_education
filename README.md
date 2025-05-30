# ML_regression_pipeline_education

"""
DISCLAIMER:

This software is provided "as is", without warranty of any kind,
express or implied, including but not limited to the warranties of
merchantability, fitness for a particular purpose, and non-infringement.

In no event shall the authors or copyright holders be liable for any claim,
damages, or other liability—whether in an action of contract, tort, or
otherwise—arising from, out of, or in connection with the software or
the use or other dealings in the software.

Users are responsible for verifying the accuracy, suitability, and
safety of this software for their specific use case. Use at your own risk.

Authors: Dan Tulpan, Luis Tedeschi
License: GNU General Public License version 3 (GPLv3)
"""

Authors: Dan Tulpan (dtulpan@uoguelph.ca) and Luis Tedeschi (luis.tedeschi@ag.tamu.edu)
Last update: May 28, 2025


Description
-----------
The Python script implements a full pipeline for ML modelling of a regression problem
  when the dataset contains single measurements for each sample/animal


Expectations
------------
- Data cleaning must be performed prior to using this script.
- The dataset must contain only numerical values, must be cleaned
   of undesired characters/errors and must not contain any missing values.
- The last column represents the predictor variable.


Dependencies
------------
To execute this script it is recommend to download and install a recent
version of Python. The script was built and executed using Python version 3.11.9.

The script requires the installation of the following Python libraries:
scikit-learn, scipy, pandas, statsmodels, numpy, matplotlib, seaborn

Depending on your desired platform/OS of development you could use one of
the following command line installation methods:

Method 1 (pip):
python3 -m pip install scikit-learn, scipy, pandas, statsmodels, numpy, matplotlib, seaborn

Method 2 (conda):
conda install scikit-learn, scipy, pandas, statsmodels, numpy, matplotlib, seaborn


How to run/execute
------------------
python3  regression_singlemeasurements_pipeline_LT.py  -in  MarshallEtAl2023_selected_measurements_noid.csv


How to add new models
---------------------
To add a new model, import it from the corresponding library and then
   follow/mimic the lines preceeded by "DAN:".
