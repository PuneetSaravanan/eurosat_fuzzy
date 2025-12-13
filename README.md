EuroSat Fuzzy data modeling.

To setup, create and enter a python venv, then run the bash script for the model you want to train:
run_both.sh = both manual model and fuzzy model
run.sh = runs just the fuzzy model
run_kmeans.sh = runs the kmeans crisp model

The first run should:
Install the necessary packages from the requirements.txt
Download the dataset from https://www.kaggle.com/datasets/apollo2506/eurosat-dataset/data
Get the features from the image (this is a long process but should only need to be done once)

Use the yamls in the configs folder to modify your fuzzy model

Once complete use the outputs/compare folder to find the summary of how the different models performed.
