Project Execution Instructions
1. Objective

Run the full DeepMG pipeline using the pre-converted trajectory data and the existing Conda environment to generate a road map and train the model.
2. Project Status and Context

You are working with a modified DeepMG repository. The necessary preparations have already been completed:

    A Python 3.6 Conda environment named deepmg_env has been created and all dependencies are installed.

    The raw trajectory data, originally in modern trajectory.pkl files, has been converted into a compatible format and saved as trajectory_converted.pkl within the polys/traj_data/ subdirectories.

    The polys/shapefile/ directory contains shapefiles defining the polygon bounds for the road sections of interest. These are not ground truth labels; the model will generate the map from the trajectories within these bounds.

3. Recap of Code Modifications

To support the custom pickle dataset, the following key changes were made to the codebase:

    New Data Loaders:

        topology_construction/pickle_loader.py: A new script to recursively find and load all trajectory data from the converted pickle files.

        geometry_translation/pickle_data_loader.py: A similar loader for the geometry translation module that handles the simplified, compatible pickle format.

    Updated Main Scripts:

        topology_construction/main.py: The map-matching phase (phase 3) was updated to check the dataset_name in the configuration. It now uses the new loader to process the custom trajectory data when "pickle" is specified.

        geometry_translation/feature_extraction.py: This script now includes a new function, extract_pickle_feature, which is a self-contained pipeline for processing the pickle dataset. It handles loading, normalizing, splitting, and saving the data into the required HDF5 format.

    New Configuration File:

        data/conf_pickle_sample.json: A new configuration file was created for the pickle dataset, pointing to the correct data directory and geographic boundaries.

4. Your Task

Your task is to activate the existing environment and execute the main data processing and training pipeline.
Execution Steps:

    Activate the Conda Environment:

    conda activate deepmg_env

    Verify Configuration File: The geographic bounds for the dataset have been calculated. Open data/conf_pickle_sample.json and ensure it contains the following values:

    "min_lon": 152.94541805799486,
    "max_lon": 152.95560887390099,
    "min_lat": -27.537016931974104,
    "max_lat": -27.516678970319138

    Run the Data Processing and Training Pipeline: Execute the following commands in sequence from the root of the project directory.

    # Step 1: Run the topology construction pipeline (all 4 phases)
    # This will perform map matching, graph extraction, link generation, and map refinement.
    python topology_construction/main.py --phase 1 --conf_path data/conf_pickle_sample.json --results_path ./data/pickle_intermediate/
    python topology_construction/main.py --phase 2 --conf_path data/conf_pickle_sample.json --results_path ./data/pickle_intermediate/
    python topology_construction/main.py --phase 3 --conf_path data/conf_pickle_sample.json --results_path ./data/pickle_intermediate/
    python topology_construction/main.py --phase 4 --conf_path data/conf_pickle_sample.json --results_path ./data/pickle_intermediate/

    # Step 2: Run the feature extraction for the geometry translation model
    python geometry_translation/feature_extraction.py data/conf_pickle_sample.json

    # Step 3: Train the geometry translation model
    python geometry_translation/train.py --conf data/conf_pickle_sample.json --dataroot ./data/pickle_processed --name my_pickle_experiment

Please execute these steps and confirm that the entire pipeline runs without errors.