Algorithm Overview

The core objective is to automatically generate a lane-level routable digital map (RDM) from low-precision GPS trajectory data. The algorithm is a sequential, three-step process designed for motorway networks.

    Network Segmentation: Identifies nodes (merges, diverges) to partition the road network into distinct, unidirectional road segments.

    Road Centerline Construction: Determines a smooth, unbiased centerline for each road segment identified in the first step.

    Lane Identification: Clusters the GPS points within each segment to identify the number of lanes, their widths, and their precise locations.

Step 1: Network Segmentation

This step identifies the points where roads merge or diverge, which are used to define the boundaries of each road segment.
1.1. Bundle Determination

    Algorithm: QuickBundles (QB) clustering algorithm.

    Input: A set of all raw GPS trajectories in the network.

    Process:

        The QB algorithm groups trajectories that follow the same path through the network. Each group is defined as a "bundle".

        Since QB was designed for 3D data, all 2D GPS trajectories are given a constant third dimension (e.g., z=0) to make them compatible.

    Output: A collection of trajectory bundles, where each bundle represents a distinct path through the network (e.g., mainline traffic, on-ramp traffic).

1.2. Node Identification

    Concept: Nodes are defined as the locations where bundles either merge or diverge. The identification relies on analyzing the "incidences" (intersections or crossovers) between trajectories of different bundles.

    Process for a Diverge:

        Consider two bundles that are separating.

        Calculate the number of incidences per unit of distance between trajectories from the two different bundles.

        Far upstream of the diverge point, this incidence rate is relatively stable. Let's call this stable rate Q.

        As the bundles separate closer to the diverge point, the incidence rate decreases, eventually reaching zero.

        The diverge node is identified at the point where the incidence rate drops to a specific fraction of the stable rate Q.

        Calibrated Parameter: The fraction for a diverge is f_Q = 0.035. The node is located where the incidence rate equals 0.035 * Q.

    Process for a Merge:

        Consider two bundles that are joining.

        Far downstream of the merge, the incidence rate is stable. Let's call this stable rate Q'.

        Upstream of the merge, the incidence rate is near zero and increases as the bundles come together.

        The merge node is identified at the point where the incidence rate has risen to a specific fraction of the stable rate Q'.

        Calibrated Parameter: The fraction for a merge is f_Q' = 0.027. The node is located where the incidence rate equals 0.027 * Q'.

1.3. Network Cutting

    Process: The identified nodes are used as cutting points to divide the entire motorway network into a set of unidirectional, homogeneous road segments. Each segment is processed independently in the subsequent steps.

Step 2: Construction of the Road Centerline

This step constructs a precise centerline for each individual road segment. The method is designed to be unbiased by the density distribution of traffic across lanes.
2.1. Dissimilarity Matrix Computation

    Algorithm: Fréchet Distance.

    Input: All trajectory paths T_r within a single road segment r.

    Process:

        For every possible pair of trajectories (i, j) in the segment, compute the Fréchet distance D_ij. This measures the similarity of the two curves.

        Normalize these distances into a dissimilarity score S_FD_ij between 0 and 1 using the following formula:

        S_FD_ij = (D_ij - min(D)) / (max(D) - min(D))

    Output: A dissimilarity matrix where each entry S_FD_ij represents how far apart trajectories i and j are. A higher score means the trajectories are more dissimilar (likely in outer lanes).

2.2. Outlier Trajectory Detection

    Algorithm: z-score.

    Process:

        Calculate the z-score for the dissimilarity scores S_FD_ij.

        Pairs of trajectories with a z-score corresponding to a z-value of 1.96 are considered outliers. This removes pairs that are excessively far apart (e.g., one trajectory is far off the road due to GPS error).

        This step removes the top ~4.56% of the most dissimilar pairs.

2.3. Centerline Point Generation

    Rationale: The centerline is assumed to be in the middle of pairs of trajectories that are far apart (i.e., those in the outermost lanes).

    Process:

        Select all non-outlier trajectory pairs where the dissimilarity score S_FD_ij is greater than a threshold S*.

        Calibrated Parameter: S = 0.60*. This ensures that selected pairs are very likely in the outermost lanes.

        Each trajectory can only be part of one selected pair.

        For each selected pair, sample points along their length at longitudinal intervals of Dx = 10 meters.

        At each 10-meter interval, calculate the lateral distance between the two trajectories in the pair and find the midpoint. This creates a set of midpoint samples for each pair.

        At each 10-meter interval, calculate the average of all midpoint samples from all selected pairs.

    Output: A sequence of averaged midpoints, which forms the initial road centerline.

2.4. Smoothing

    Algorithm: A custom iterative smoothing algorithm (Pseudo Code 1 in the paper).

    Input: The set of points W forming the initial centerline.

    Process:

        The algorithm iteratively adjusts the heading (θ_w) of each point w in the centerline.

        It identifies points that create sharp turns by checking if the sign of their heading change is different from their neighbors.

        The heading of such points is adjusted to be the average of its own heading and the next point's heading: θ_w_new = (θ_w + θ_w+1) / 2.

        The loop continues until the maximum adjustment made to any point in an iteration is below a small threshold. This typically takes 2-5 iterations.

    Output: A smooth, final road centerline for the segment.

Step 3: Identification of the Lanes

This final step uses the constructed centerline as a reference to cluster GPS points and identify the lanes.
3.1. Trajectory Point Outlier Detection

This is a two-stage process to remove erroneous GPS points.

    Stage 1: Logical Removal

        For a given road segment, analyze the distribution of all trajectory points' lateral distances from the centerline.

        Do the same for the road segment traveling in the opposite direction.

        The two distribution curves will intersect. This intersection point is considered the logical boundary between the two directions of travel.

        Any point located beyond this intersection point (i.e., on the wrong side of the motorway) is removed as an obvious outlier.

    Stage 2: Local Outlier Factor (LOF)

        Algorithm: Local Outlier Factor (LOF).

        Input: The remaining trajectory points after Stage 1.

        Process:

            LOF assigns a score to each point based on its local density relative to its neighbors. A score > 1 suggests it might be an outlier.

            The neighborhood size k is determined by gradually increasing it until the LOF scores stabilize.

            The LOF threshold for outlier removal is determined by plotting LOF scores against the distance from the centerline. A sudden jump or "elbow" in the plot indicates the boundary between inliers and outliers. The average LOF value at this elbow (calibrated to 1.09 in the example) is used as the threshold.

            All points with an LOF score above this threshold are removed.

3.2. Initial Lane Estimation and Lane Drop/Addition Detection

    Process:

        After outlier removal, the maximum lateral distance of the remaining points from the centerline defines the road width.

        An initial guess for the number of lanes, C, is made by dividing the road width by a standard lane width (3.75 meters).

        To detect changes in the number of lanes, the road width is checked at 10-meter cross-sections along the segment.

        A lane drop/addition is confirmed if two criteria are met:

            The change in width (approx. +/- 3.75m) persists for at least 100 meters.

            The change occurs adjacent to a node identified in Step 1.

3.3. Lane Identification via GMM

    Algorithm: Gaussian Mixture Model (GMM).

    Input: The cleaned set of all trajectory points for the entire segment and their lateral distances from the centerline.

    Process:

        The GMM is applied to the lateral distance data for the entire segment at once, not cross-section by cross-section. This ensures lane widths are constant.

        The algorithm is run three times, for C-1, C, and C+1 clusters (lanes), where C is the initial guess.

        Constraints on GMM:

            Zero Covariance: The covariance between clusters is assumed to be zero, meaning the normal distributions for each lane are independent.

            Variance Constraint: The standard deviation (sqrt(Σ_m)) for each cluster m is constrained to be between 0.90 and 1.02. This prevents lanes from being estimated as too wide or too narrow.

            Equal Initial Weights: For the first iteration, the weight of each cluster (π_m) is assumed to be equal. (Optionally, these can be initialized with data from loop detectors for higher accuracy).

    Determining the Correct Number of Lanes (C'):

        Calinski-Harabasz Index (CHI): This index is used to score the clustering quality for C-1, C, and C+1. The number of clusters with the best score is chosen.

        Kolmogorov-Smirnov Goodness of Fit (KSG) Test: After clustering, this test is run on the points within each identified lane to verify that they follow a normal distribution, confirming the validity of the GMM assumption.

3.4. Iterative Centerline Correction

    Process:

        After the lanes are identified, the initial centerline from Step 2 is refined.

        If there is an odd number of lanes, the centerline is shifted to align with the center of the middle lane.

        If there is an even number of lanes, the centerline is shifted to the midpoint between the two central lanes.

        The entire lane identification process (Step 3) is repeated with this new, shifted centerline.

        This loop continues until the required shift of the centerline is less than a threshold (e.g., 1 cm).

3.5. Final Lane Boundary Determination

    Process: The boundary between any two adjacent lanes is defined as the intersection point of their respective normal distribution curves as determined by the GMM.