Lane-Level Routable Map Reconstruction

This repository contains a Python implementation of the methodology described in the paper "Lane-level routable digital map reconstruction for motorway networks using low-precision GPS data" by Arman et al.

The code is structured into modules that correspond to the three main steps of the algorithm:

    Network Segmentation: Identifying nodes where roads merge or diverge using a trajectory clustering approach.

    Road Centerline Construction: Creating a smooth, unbiased centerline for each road segment using Fréchet distance to identify the outermost trajectories.

    Lane Identification: Clustering GPS points using a constrained Gaussian Mixture Model (GMM) to detect and define individual traffic lanes.

Repository Structure

.
├── data/
│   └── (Download Geolife dataset here)
├── output/
│   └── (Generated maps and plots will be saved here)
├── main.py
├── data_loader.py
├── step1_network_segmentation.py
├── step2_centerline_construction.py
├── step3_lane_identification.py
├── utils.py
├── requirements.txt
└── README.md

Setup and Installation
1. Create the File Structure

Recreate the file and folder structure as shown above on your local machine.
2. Install Dependencies

Install the required Python libraries using pip:

pip install -r requirements.txt

3. Download the Dataset

This implementation is configured to use the Geolife GPS Trajectories dataset from Microsoft Research as a substitute for the private dataset used in the paper.

    Download: Get the dataset from Microsoft Research Geolife GPS Trajectories.

    Extract: Unzip the downloaded file.

    Place: Copy the extracted Data directory into the data/ folder within this project. The final path should look like data/Data/000/Trajectory/20081023025304.plt.

How to Run

To run the full pipeline, execute the main.py script from your terminal:

python main.py

The script will load a sample of the Geolife data, perform the three reconstruction steps, and save visualizations of the detected centerlines and lanes into the output/ directory.
Notes

    Parameters: The paper mentions several parameters that require calibration (e.g., f_Q, S*, LOF threshold). The values in this code are set to reasonable defaults but may need tuning for different datasets or road types.

    Computational Cost: Calculating the pairwise Fréchet distance matrix is computationally intensive. The main.py script is set to process a small subset of the data for demonstration purposes.

    Coordinate Systems: The code uses the WGS84 (EPSG:4326) standard for geographic coordinates and UTM for projected cartesian coordinates to perform distance calculations accurately.