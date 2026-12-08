import pandas as pd
import numpy as np
import os 
import pyarrow.feather as feather
from shapely.geometry import Polygon
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon, Point
from scipy.spatial.distance import cdist
from shapely.affinity import scale
from shapely.wkt import dumps as wkt_dumps
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
import cv2
from shapely import wkt
from shapely.affinity import scale
from shapely.wkt import loads as load_wkt
import random
from itertools import combinations
from joblib import Parallel, delayed
import re
from itertools import product
from collections import defaultdict, Counter
import itertools
import copy
from scipy.ndimage import label, find_objects
from scipy.spatial.distance import pdist


class FedStarvedAnalysis:

    def __init__(self, directory):

        self.directory = directory 
        self.track_files = [] # list of the files 
        self.matching_pairs = []
        self.track_data = {}  # Initialize the track_data dictionary # actually has the data so we dont have to keep reloading 
        
        self.perimeter()
        self.tracks()
        self.match_files()

        self.use_shorten = True 
        self.shorten_duration = None



    # METHOD TRACKS: IDENTIES AND STORES THE SLEAP TRACK FILES; TRACK DATA IS SUBSEQUENTLY READ  

    def tracks(self):
        # 2024-04-30_14-31-44_td5.000_2024-04-30_14-31-44_td5.analysis.csv
        self.track_files = [f for f in os.listdir(self.directory) if f.endswith('tracks.feather')]
    
        for track_file in self.track_files: 
            track_path = os.path.join(self.directory, track_file)
            df = pd.read_feather(track_path)
            self.track_data[track_file] = df
    
   # METHOD SHORTEN: OPTIONAL METHOD TO SHORTEN THE TRACK FILES TO INCLUDE UP TO A CERTAIN FRAME  
    
    def shorten(self, frame=-1):

        for track_file in self.track_files:

            df = self.track_data[track_file]
            df = df[df['frame'] <= frame]
            self.track_data[track_file] = df # update the track data 

        self.use_shorten = True
        # shorten_duration stays None so output file names are unchanged (no _<frame> suffix)

        
    ### METHOD DIGGING_MASK: FILTERS FOR NON-DIGGING LARVAE

    def digging_mask(self):

        for track_file in self.track_files:
            df = self.track_data[track_file]
            df = self.compute_digging(df)
            # df.to_csv(os.path.join(self.directory, 'digging.csv'), index=False) # get rid 
            self.track_data[track_file] = df[df['digging_status'] == False].copy()
    
    

    # OLD PERIMETER METHOD (HoughCircles on frame 10 only) - COMMENTED OUT Dec 2026, replaced by the new perimeter method below
    #
    # # METHOD PERIMETER: IDENTIFY XY CENTRE POINTS AND PERIMETER OF THE PETRI DISH
    #
    # def perimeter(self):
    #
    #     # function to process the video 1) identify centre coordinates and the perimeter
    #     def process_video(video_path):
    #         video_name = os.path.splitext(os.path.basename(video_path))[0]
    #
    #         # Check if the perimeter file already exists
    #         wkt_file_path = os.path.join(self.directory, f"{video_name}_perimeter.wkt")
    #         if os.path.exists(wkt_file_path):
    #             return
    #
    #         def detect_largest_circle(frame):
    #             gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    #             gray_blurred = cv2.medianBlur(gray, 5)
    #
    #             circles = cv2.HoughCircles(gray_blurred, cv2.HOUGH_GRADIENT, dp=1.0, minDist=100,
    #                                    param1=500, param2=50, minRadius=400, maxRadius=600)
    #             if circles is not None:
    #                 largest_circle = max(circles[0, :], key=lambda c: c[2])  # No rounding for accuracy
    #                 return largest_circle  # x, y, r (center coordinates and radius)
    #             return None
    #
    #         def circle_to_polygon(x, y, radius, num_points=100):
    #             angles = np.linspace(0, 2 * np.pi, num_points)
    #             points = [(x + radius * np.cos(angle), y + radius * np.sin(angle)) for angle in angles]
    #             return Polygon(points)
    #
    #         cap = cv2.VideoCapture(video_path)
    #         cap.set(cv2.CAP_PROP_POS_FRAMES, 10) # frame 10
    #         ret, frame = cap.read()
    #
    #         if ret:
    #             circle = detect_largest_circle(frame)
    #             if circle is not None:
    #                 x, y, r = circle
    #                 petri_dish_boundary = circle_to_polygon(x, y, r)
    #
    #                 save_dir = self.directory
    #                 wkt_file_path = os.path.join(save_dir, f"{video_name}_perimeter.wkt")
    #                 with open(wkt_file_path, 'w') as f:
    #                     f.write(petri_dish_boundary.wkt)
    #
    #                 # Draw the circle on the frame
    #                 cv2.circle(frame, (int(x), int(y)), int(r), (0, 255, 0), 2)
    #
    #                 # Updated PNG-saving logic
    #                 frame_with_boundary_path = os.path.join(save_dir, f"{video_name}_perimeter.png")
    #                 cv2.imwrite(frame_with_boundary_path, frame)
    #
    #             else:
    #                 print(f"No Perimeter detected for {video_name} .")
    #         else:
    #             print(f"Failed to extract the 10th frame from the video.")
    #
    #         cap.release()
    #         return None
    #
    #     # Iterate through video files in the directory
    #     video_files = [f for f in os.listdir(self.directory) if f.endswith('.mp4')]
    #     for file in video_files:
    #         video_path = os.path.join(self.directory, file)
    #         process_video(video_path)



    # METHOD PERIMETER: IDENTIFY XY CENTRE POINTS AND PERIMETER OF THE PETRI DISH
    #
    # NEW METHOD (Dec 2026) - replaces the old HoughCircles method, which is commented out above.
    # The video is black outside the dish, so the dish is the one large bright region in the frame.
    # For several frames spread through the video:
    #   1) find the large bright region (the dish)
    #   2) take its outer boundary (the outer edge of the rim)
    #   3) fit a circle to that boundary, ignoring boundary points that sit off the circle (e.g. a paintbrush in shot)
    # The final circle is the median of the frames that gave a good fit and agree with each other.
    # Outputs are the same as before: <video>_perimeter.wkt and <video>_perimeter.png in the same directory.
    # Existing perimeter files are ALWAYS replaced.
    # If no perimeter can be detected a WARNING is printed and no new file is written for that video.

    def perimeter(self):

        # SETTINGS
        n_frames = 5                    # number of frames sampled across each video
        brightness_cutoff = 20          # outside the dish is black (0); the rim is far brighter than this
        min_radius, max_radius = 400, 600   # allowed dish radius in pixels (same limits as the old method)
        max_fit_error = 3.0             # max RMS distance (pixels) between the dish boundary and the fitted circle
        min_fraction_on_circle = 0.8    # at least this fraction of the dish boundary must lie on the fitted circle
        max_frame_disagreement = 5.0    # frames whose diameter is more than this many pixels from the median are ignored

        failed_videos = []

        # least-squares circle through a set of xy points -> x, y, r (centre coordinates and radius)
        def fit_circle(points):
            px, py = points[:, 0], points[:, 1]

            # quick algebraic fit
            A = np.column_stack([2 * px, 2 * py, np.ones(len(px))])
            b = px ** 2 + py ** 2
            solution = np.linalg.lstsq(A, b, rcond=None)[0]
            x, y = solution[0], solution[1]
            r = np.sqrt(solution[2] + x ** 2 + y ** 2)

            # refine so that the distances from the points to the circle are as small as possible
            for _ in range(20):
                dx, dy = px - x, py - y
                distance = np.hypot(dx, dy)
                J = np.column_stack([-dx / distance, -dy / distance, -np.ones(len(px))])
                step = np.linalg.lstsq(J, -(distance - r), rcond=None)[0]
                x, y, r = x + step[0], y + step[1], r + step[2]
                if np.abs(step).max() < 1e-6:
                    break

            return x, y, r

        # circle fit that ignores boundary points sitting off the circle
        def fit_circle_robust(points):
            on_circle = np.ones(len(points), dtype=bool)

            for _ in range(6):
                x, y, r = fit_circle(points[on_circle])
                distance = np.hypot(points[:, 0] - x, points[:, 1] - y) - r  # distance of every boundary point from the circle
                spread = 1.4826 * np.median(np.abs(distance[on_circle] - np.median(distance[on_circle])))
                new_on_circle = np.abs(distance) < max(3 * spread, 1.0)
                if new_on_circle.sum() < 10 or np.array_equal(new_on_circle, on_circle):
                    break
                on_circle = new_on_circle

            distance = np.hypot(points[:, 0] - x, points[:, 1] - y) - r
            return x, y, r, on_circle, distance

        # detect the outer edge of the dish in one frame -> x, y, r (or None if no good circle)
        def detect_dish(frame):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bright = (gray > brightness_cutoff).astype(np.uint8)

            # the largest bright region is the dish
            n_regions, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
            if n_regions < 2:
                return None
            dish_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            dish = (labels == dish_label).astype(np.uint8)

            # outer boundary of the dish
            contours = cv2.findContours(dish, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
            boundary = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)

            # ignore boundary points on the edge of the image (in case the dish is cut off by the frame)
            height, width = gray.shape
            inside_image = ((boundary[:, 0] > 1) & (boundary[:, 0] < width - 2) &
                            (boundary[:, 1] > 1) & (boundary[:, 1] < height - 2))
            boundary = boundary[inside_image]
            if len(boundary) < 100:
                return None

            x, y, r, on_circle, distance = fit_circle_robust(boundary)
            fit_error = np.sqrt(np.mean(distance[on_circle] ** 2))

            # only keep the circle if it is a plausible, well-fitted dish
            if not (min_radius <= r <= max_radius):
                return None
            if fit_error > max_fit_error or on_circle.mean() < min_fraction_on_circle:
                return None

            return x, y, r  # x, y, r (center coordinates and radius)

        def circle_to_polygon(x, y, radius, num_points=100):
            angles = np.linspace(0, 2 * np.pi, num_points)
            points = [(x + radius * np.cos(angle), y + radius * np.sin(angle)) for angle in angles]
            return Polygon(points)

        # function to process the video 1) identify centre coordinates and the perimeter
        def process_video(video_path):
            video_name = os.path.splitext(os.path.basename(video_path))[0]

            save_dir = self.directory
            wkt_file_path = os.path.join(save_dir, f"{video_name}_perimeter.wkt")
            frame_with_boundary_path = os.path.join(save_dir, f"{video_name}_perimeter.png")

            # NOTE: no check for an existing perimeter file - the perimeter is always re-detected and replaced

            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # frames spread through the video (frame 10 up to 10 frames before the end)
            if total_frames > 20:
                frame_numbers = sorted(set(np.linspace(10, total_frames - 10, n_frames).astype(int).tolist()))
            else:
                frame_numbers = [10]  # frame 10

            circles = []           # x, y, r for every frame with a good circle
            example_frame = None   # first frame with a good circle (used for the png)

            for frame_number in frame_numbers:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ret, frame = cap.read()
                if not ret:
                    continue

                circle = detect_dish(frame)
                if circle is not None:
                    circles.append(circle)
                    if example_frame is None:
                        example_frame = frame

            cap.release()

            # keep the frames that agree with each other on the diameter
            if len(circles) > 0:
                circles = np.array(circles)
                diameters = 2 * circles[:, 2]
                circles = circles[np.abs(diameters - np.median(diameters)) <= max_frame_disagreement]

            frames_needed = min(2, len(frame_numbers))

            if len(circles) >= frames_needed:
                x, y, r = np.median(circles, axis=0)  # median centre and radius across frames
                petri_dish_boundary = circle_to_polygon(x, y, r)

                with open(wkt_file_path, 'w') as f:
                    f.write(petri_dish_boundary.wkt)

                # Draw the circle on the frame
                cv2.circle(example_frame, (int(round(x)), int(round(y))), int(round(r)), (0, 255, 0), 2)
                cv2.imwrite(frame_with_boundary_path, example_frame)

                print(f"Perimeter detected for {video_name}: diameter {2 * r:.1f} pixels ({len(circles)}/{len(frame_numbers)} frames)")

            else:
                failed_videos.append(video_name)
                print(f"WARNING: No Perimeter detected for {video_name} (good circle in {len(circles)}/{len(frame_numbers)} frames).")
                if os.path.exists(wkt_file_path):
                    print(f"WARNING: an OLD perimeter file exists for {video_name} and was NOT replaced - check it.")

            return None

        # Iterate through video files in the directory
        video_files = sorted([f for f in os.listdir(self.directory) if f.endswith('.mp4')])
        for file in video_files:
            video_path = os.path.join(self.directory, file)
            process_video(video_path)

        # summary so it is obvious if any perimeter was not detected
        if failed_videos:
            print(f"\nWARNING: perimeter NOT detected for {len(failed_videos)} video(s) in {self.directory}:")
            for video_name in failed_videos:
                print(f"    {video_name}")
        else:
            print(f"Perimeter detected for all {len(video_files)} videos in {self.directory}")
    
    
    
    # METHOD MATCH_FILES: MATCHES THE TRACK FILES WITH THEIR COORDINATE FILES (BY EXTENTION THE HOLE POLYGON)

    def match_files(self):
        # Initialize a list for all matching pairs
        self.matching_pairs = []

        # Gather all video and perimeter files
        video_files = [f for f in os.listdir(self.directory) if f.endswith('.mp4')]
        perimeter_files = [f for f in os.listdir(self.directory) if f.endswith('_perimeter.wkt')]

        # Iterate over all track files
        for track_file in self.track_files:
            # Extract the common prefix from the track file
            track_prefix = '_'.join(track_file.split('_')[:3]).replace('.tracks.feather', '')
            matched_data = {
                'track_file': track_file,
                'video_file': None,
                'perimeter_file': None}


            # Match with video files
            for video_file in video_files:
                video_prefix = '_'.join(video_file.split('_')[:3]).rsplit('.', 1)[0]
                if video_prefix == track_prefix:
                    matched_data['video_file'] = video_file

            # Match with perimeter files
            for perimeter_file in perimeter_files:
                perimeter_prefix = '_'.join(perimeter_file.split('_')[:3]).rsplit('.', 1)[0]
                if perimeter_prefix == track_prefix:
                    matched_data['perimeter_file'] = perimeter_file
                    # print(f"Match found: {track_file} with {perimeter_file}")

                    # Read the perimeter file and parse it into a Polygon object
                    perimeter_path = os.path.join(self.directory, perimeter_file)
                    with open(perimeter_path, 'r') as f:
                        perimeter_wkt = f.read()

                    polygon = wkt.loads(perimeter_wkt)

                    matched_data['perimeter_polygon'] = polygon           
                    
            # Append the matched data to the matching_pairs list
            self.matching_pairs.append(matched_data)
    
    # METHOD CONVERSION:CONVERTS EACH FILE FROM PIXELS INTO MM

    def conversion(self):

        default_used = []  # track files where the default conversion factor (90/1032) had to be used

        for match in self.matching_pairs:
            
            perimeter_polygon = match.get('perimeter_polygon')
            
            if perimeter_polygon:
                # Calculate the diameter of the perimeter 
                minx, miny, maxx, maxy = perimeter_polygon.bounds
                diameter = maxx - minx  # This assumes the perimeter is a circle and uses its width as the diameter.

                conversion_factor = 90 / diameter # 90mm 

                # IF PERIMETER DETECTED BADLY 
                threshold = 0.09 #
                if conversion_factor > threshold:
                    print(f"WARNING: DEFAULT CONVERSION FACTOR (90/1032) USED for {match['track_file']} - perimeter gives {conversion_factor:.3f}, which is above the threshold {threshold}")
                    conversion_factor = 90 / 1032  # Use the old conversion factor
                    default_used.append(match['track_file'])
              

                # scaled_perimeter_polygon = scale(perimeter_polygon, xfact=conversion_factor, yfact=conversion_factor,  origin=(0, 0))
                perimeter_coordinates = np.array(perimeter_polygon.exterior.coords)
                perimeter_coordinates *= conversion_factor
                scaled_perimeter_polygon = Polygon(perimeter_coordinates)

                match['perimeter_polygon'] = scaled_perimeter_polygon  # Update the scaled polygon.


                track_file = match['track_file']
                track_data = self.track_data[track_file]

                pixel_columns = ['x_tail', 'y_tail', 'x_body', 'y_body', 'x_head', 'y_head']
                track_data[pixel_columns] = track_data[pixel_columns] * conversion_factor
                self.track_data[track_file] = track_data  # Update the track data.
                print(f"Conversion applied for {track_file} with conversion factor: {conversion_factor:.3f}")
            
            else:
                print(f"WARNING: DEFAULT CONVERSION FACTOR (90/1032) USED for {match['track_file']} - no perimeter detected")
  
                conversion_factor = 90 / 1032 # the one i used to use 
                default_used.append(match['track_file'])
                
                track_file = match['track_file']
                track_data = self.track_data[track_file]

                pixel_columns = ['x_tail', 'y_tail', 'x_body', 'y_body', 'x_head', 'y_head']
                track_data[pixel_columns] = track_data[pixel_columns] * conversion_factor
                self.track_data[track_file] = track_data  # Update the track data.
                print(f"Conversion applied for {track_file} with conversion factor: {conversion_factor:.3f}")

        # summary so it is obvious when the default conversion factor was used
        if default_used:
            print(f"\nWARNING: the default conversion factor (90/1032) was used for {len(default_used)} file(s) in {self.directory}:")
            for track_file in default_used:
                print(f"    {track_file}")
        else:
            print("Default conversion factor not used - every file was converted with its own detected perimeter.")

    
    # METHOD FILTERING_FILES: KEEPS FILES THAT PASS THE CHOSEN FILTER
    # filtering_for='touching': keeps files where any node (head/body/tail) of one larva
    # comes within node_contact_threshold mm (<=) of any node of the other larva
    #
    # included_files.csv also records, for every file (kept or not):
    #   min_node_node_distance_mm : closest any node - any node distance in the video
    #   within_5mm                : any node-node distance <= proximity_threshold mm at any point
    #   left / left_frame         : first frame with fewer than 2 larvae (run after digging_mask,
    #                               so a digging larva counts as gone)
    #   outcome                   : touched          - passed the touching filter
    #                               left_after_5mm   - never touched, within 5mm before a larva left
    #                               left_without_5mm - never touched, not within 5mm before a larva left
    #                               stayed_no_touch  - never touched, both larvae there until the end

    def filtering_files(self, filtering_for='touching', node_contact_threshold=1, proximity_threshold=5):

        valid_filters = ['touching']
        if filtering_for not in valid_filters:
            raise ValueError(f"Unknown filtering_for='{filtering_for}'. Options: {valid_filters}")

        results = []
        included_track_files = []
        included_matching_pairs = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].copy()

            passed_filter = False
            min_distance = np.nan
            within_proximity = False
            within_proximity_before_left = False
            left_frame = None

            if not df.empty:
                # leaving: first frame with fewer than 2 larvae (frames with no rows count as 0 larvae)
                larvae_per_frame = (
                    df.groupby('frame')['track_id'].nunique()
                      .reindex(range(int(df['frame'].min()), int(df['frame'].max()) + 1), fill_value=0)
                )
                fewer_than_two = larvae_per_frame[larvae_per_frame < 2]
                if not fewer_than_two.empty:
                    left_frame = int(fewer_than_two.index[0])

                # only use frames where exactly two larvae are present
                df = df.sort_values(['frame', 'track_id'])
                row_counts = df.groupby('frame')['track_id'].transform('size')
                track_counts = df.groupby('frame')['track_id'].transform('nunique')
                df_two = df[(row_counts == 2) & (track_counts == 2)]

                if not df_two.empty:
                    first_larvae = df_two.groupby('frame').nth(0)
                    second_larvae = df_two.groupby('frame').nth(1)

                    nodes_1 = np.stack([
                        first_larvae[['x_head', 'y_head']].to_numpy(dtype=float),
                        first_larvae[['x_body', 'y_body']].to_numpy(dtype=float),
                        first_larvae[['x_tail', 'y_tail']].to_numpy(dtype=float),
                    ], axis=1)

                    nodes_2 = np.stack([
                        second_larvae[['x_head', 'y_head']].to_numpy(dtype=float),
                        second_larvae[['x_body', 'y_body']].to_numpy(dtype=float),
                        second_larvae[['x_tail', 'y_tail']].to_numpy(dtype=float),
                    ], axis=1)

                    if filtering_for == 'touching':
                        node_node_distances = np.linalg.norm(
                            nodes_1[:, :, None, :] - nodes_2[:, None, :, :],
                            axis=3
                        ).ravel()
                        node_node_distances = node_node_distances[np.isfinite(node_node_distances)]
                        passed_filter = bool(
                            node_node_distances.size > 0
                            and node_node_distances.min() <= node_contact_threshold
                        )

                    # extra columns: closest node-node distance per frame (frames in df_two order)
                    frame_distances = np.linalg.norm(
                        nodes_1[:, :, None, :] - nodes_2[:, None, :, :],
                        axis=3
                    ).reshape(len(nodes_1), -1)
                    frame_distances = np.where(np.isfinite(frame_distances), frame_distances, np.inf)
                    frame_min = frame_distances.min(axis=1)
                    frames_two = df_two['frame'].to_numpy()[::2]

                    if np.isfinite(frame_min).any():
                        min_distance = float(frame_min.min())
                    within_proximity = bool((frame_min <= proximity_threshold).any())

                    if left_frame is not None:
                        before_left = frames_two < left_frame
                    else:
                        before_left = np.ones(len(frames_two), dtype=bool)
                    within_proximity_before_left = bool((frame_min[before_left] <= proximity_threshold).any())

            if passed_filter:
                outcome = 'touched'
            elif left_frame is not None:
                outcome = (f'left_after_{proximity_threshold}mm' if within_proximity_before_left
                           else f'left_without_{proximity_threshold}mm')
            else:
                outcome = 'stayed_no_touch'

            results.append({
                'file_name': track_file,
                'filtering_for': filtering_for,
                'passed_filter': 'Y' if passed_filter else 'N',
                'min_node_node_distance_mm': min_distance,
                f'within_{proximity_threshold}mm': 'Y' if within_proximity else 'N',
                'left': 'Y' if left_frame is not None else 'N',
                'left_frame': left_frame,
                'outcome': outcome,
            })

            if passed_filter:
                included_track_files.append(track_file)
                included_matching_pairs.append(match)

        included_files = pd.DataFrame(results)
        if not included_files.empty:
            included_files['left_frame'] = included_files['left_frame'].astype('Int64')
        included_files.to_csv(os.path.join(self.directory, "included_files.csv"), index=False)

        self.track_files = included_track_files
        self.matching_pairs = included_matching_pairs
        self.track_data = {
            track_file: self.track_data[track_file]
            for track_file in included_track_files
        }

        print(f"Saved included files filter to: {os.path.join(self.directory, 'included_files.csv')}")
        print(f"Included {len(included_track_files)} of {len(results)} files after filtering ({filtering_for}).")
        if not included_files.empty:
            print(included_files['outcome'].value_counts().to_string())

        return included_files



    # METHOD FIRST_INTERACTION: FINDS THE FIRST INTERACTION BETWEEN THE TWO LARVAE IN EACH FILE

    def first_interaction(self, contact_threshold=1, end_threshold=1.5):

        """
        For each file, find the first interaction between the two larvae.
        - starts on the first frame where any node-node distance is < contact_threshold (mm)
        - ends once every node-node distance is > end_threshold (mm)
        - frames without both larvae (e.g. removed by digging_mask) are skipped,
          they do not end the interaction
        Output: one row per file with the start frame, duration and the initial
        node-node type (closest node pair on the first contact frame)
        """

        parts = ['head', 'body', 'tail']
        rows = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            result = {
                'file': track_file,
                'track_1': np.nan,
                'track_2': np.nan,
                'start_frame': np.nan,
                'end_frame': np.nan,
                'duration_frames': np.nan,
                'initial_type': None,
                'track_1_node': None,
                'track_2_node': None,
                'initial_distance': np.nan,
                'ended_by_video_end': np.nan,
            }

            # only use frames where exactly two larvae are present
            df = df.sort_values(['frame', 'track_id'])
            row_counts = df.groupby('frame')['track_id'].transform('size')
            track_counts = df.groupby('frame')['track_id'].transform('nunique')
            df_two = df[(row_counts == 2) & (track_counts == 2)]

            if df_two.empty:
                print(f"No frames with two larvae for {track_file}")
                rows.append(result)
                continue

            # sorted by frame then track_id, so rows alternate larva 1 / larva 2
            larva_1 = df_two.iloc[0::2]
            larva_2 = df_two.iloc[1::2]
            frames = larva_1['frame'].to_numpy()

            nodes_1 = np.stack([larva_1[[f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            nodes_2 = np.stack([larva_2[[f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)

            # all 9 node-node distances per frame (larva 1 node x larva 2 node)
            dists = np.linalg.norm(nodes_1[:, :, None, :] - nodes_2[:, None, :, :], axis=3)
            dists = np.where(np.isfinite(dists), dists, np.inf).reshape(len(frames), 9)
            min_dist = dists.min(axis=1)
            min_idx = dists.argmin(axis=1)
            valid = np.isfinite(min_dist)

            # ---- start: first frame with any node-node < contact_threshold ----
            contact = min_dist < contact_threshold
            if not contact.any():
                print(f"No interaction for {track_file}")
                rows.append(result)
                continue

            start = int(np.argmax(contact))
            node_1 = parts[min_idx[start] // 3]
            node_2 = parts[min_idx[start] % 3]

            # ---- end: first later frame where every node-node > end_threshold ----
            separated = valid & (min_dist > end_threshold)
            separated[:start + 1] = False

            if separated.any():
                end_exclusive = int(np.argmax(separated))
                ended_by_video_end = False
            else:
                end_exclusive = len(frames)
                ended_by_video_end = True

            # last frame (with both larvae) still in the interaction
            in_bout = np.where(valid[start:end_exclusive])[0]
            end = start + int(in_bout[-1])

            result.update({
                'track_1': larva_1['track_id'].iloc[start],
                'track_2': larva_2['track_id'].iloc[start],
                'start_frame': frames[start],
                'end_frame': frames[end],
                'duration_frames': frames[end] - frames[start] + 1,
                'initial_type': '_'.join(sorted([node_1, node_2])),
                'track_1_node': node_1,
                'track_2_node': node_2,
                'initial_distance': min_dist[start],
                'ended_by_video_end': ended_by_video_end,
            })
            rows.append(result)

        first_df = pd.DataFrame(rows)

        suffix = f"_{self.shorten_duration}" if self.shorten_duration is not None else ""
        filename = f"first_interaction_{contact_threshold}mm{suffix}.csv"
        first_df.to_csv(os.path.join(self.directory, filename), index=False)
        print(f"Saved first interactions to: {os.path.join(self.directory, filename)}")

        return first_df




    # METHOD POST_FIRST_INTERACTION: EACH LARVA, FRAME BY FRAME, AROUND THE FIRST CONTACT
    # frame 0 = first frame where any node-node distance is < contact_threshold mm (same test as first_interaction)
    # one row per frame per larva from -window to +window frames (1 frame = 1 s)
    # run after digging_mask + conversion

    def post_first_interaction(self, contact_threshold=1, window=20):

        """
        For each file, find the first contact (frame 0) and follow both larvae from
        -window to +window frames around it. One row per frame per larva.

        Fixed for the whole event:
            initial_type       - closest node pair on frame 0 (e.g. head_tail)
            own_node_at_0      - this larva's node in that pair
            partner_node_at_0  - the other larva's node in that pair

        Frame by frame:
            touching                    - any node-node distance < contact_threshold
            current_type                - closest node pair while touching (None when not touching)
            speed                       - body displacement since the previous frame (mm/frame = mm/s at 1 fps)
            dist_initial_nodes          - distance between the two nodes that touched on frame 0
            min_dist                    - closest node-node distance between the two larvae
            approach_angle              - angle between this larva's body->head vector and the vector from
                                          its head to the other larva's closest node (0 deg = pointing at it)
            approach_angle_touched_node - same, but to the other larva's node that touched on frame 0
            x_/y_ head, body, tail      - this larva's node coordinates (mm)

        Frames where a larva is missing (e.g. removed by digging_mask) or outside the
        video stay in the table with NaN measures; both_present says which frames these are.
        """

        parts = ['head', 'body', 'tail']
        pair_names = [(p1, p2) for p1 in parts for p2 in parts]   # larva a node x larva b node
        condition = os.path.basename(os.path.normpath(self.directory))
        rows = []

        def approach_angle(own, target_x, target_y):
            # own body->head vs own head->target, in degrees
            v1_x = own['x_head'] - own['x_body']
            v1_y = own['y_head'] - own['y_body']
            v2_x = target_x - own['x_head']
            v2_y = target_y - own['y_head']
            dot = v1_x * v2_x + v1_y * v2_y
            mag = np.hypot(v1_x, v1_y) * np.hypot(v2_x, v2_y)
            with np.errstate(invalid='ignore', divide='ignore'):
                cos = np.clip(np.where(mag > 0, dot / mag, np.nan), -1, 1)
            return np.degrees(np.arccos(cos))

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]
            df = df.dropna(subset=['frame', 'track_id']).drop_duplicates(subset=['frame', 'track_id'])

            # ---- frame 0: same rule as first_interaction (frames with exactly two larvae) ----
            df = df.sort_values(['frame', 'track_id'])
            row_counts = df.groupby('frame')['track_id'].transform('size')
            df_two = df[row_counts == 2]

            if df_two.empty:
                print(f"No frames with two larvae for {track_file}")
                continue

            larva_1 = df_two.iloc[0::2]
            larva_2 = df_two.iloc[1::2]
            nodes_1 = np.stack([larva_1[[f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            nodes_2 = np.stack([larva_2[[f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            dists = np.linalg.norm(nodes_1[:, :, None, :] - nodes_2[:, None, :, :], axis=3)
            dists = np.where(np.isfinite(dists), dists, np.inf).reshape(len(larva_1), 9)
            contact = dists.min(axis=1) < contact_threshold

            if not contact.any():
                print(f"No interaction for {track_file}")
                continue

            start = int(np.argmax(contact))
            frame_0 = larva_1['frame'].iloc[start]
            track_a = larva_1['track_id'].iloc[start]
            track_b = larva_2['track_id'].iloc[start]
            node_a, node_b = pair_names[int(dists[start].argmin())]
            initial_type = '_'.join(sorted([node_a, node_b]))

            # ---- both larvae on every frame of the window (+1 frame before, for speed) ----
            frames = np.arange(frame_0 - window - 1, frame_0 + window + 1)
            cols = [f'{c}_{p}' for p in parts for c in ('x', 'y')]
            A = df[df['track_id'] == track_a].set_index('frame')[cols].reindex(frames)
            B = df[df['track_id'] == track_b].set_index('frame')[cols].reindex(frames)

            # all 9 node-node distances per frame
            D = np.column_stack([
                np.hypot(A[f'x_{p1}'] - B[f'x_{p2}'], A[f'y_{p1}'] - B[f'y_{p2}'])
                for p1, p2 in pair_names
            ])
            both_present = ~np.isnan(D).all(axis=1)
            D_inf = np.where(np.isnan(D), np.inf, D)
            min_dist = np.where(both_present, D_inf.min(axis=1), np.nan)
            closest = D_inf.argmin(axis=1)

            touching = pd.array(np.where(both_present, min_dist < contact_threshold, pd.NA), dtype='boolean')
            current_type = [
                '_'.join(sorted(pair_names[k])) if t is True else None
                for k, t in zip(closest, touching.to_numpy(dtype=object, na_value=None))
            ]
            dist_initial_nodes = np.hypot(A[f'x_{node_a}'] - B[f'x_{node_b}'],
                                          A[f'y_{node_a}'] - B[f'y_{node_b}']).to_numpy()

            # each larva, from its own point of view
            for track, own, other, own_node, partner_node in [
                (track_a, A, B, node_a, node_b),
                (track_b, B, A, node_b, node_a),
            ]:
                own_present = own['x_body'].notna().to_numpy()

                # speed: body step from the previous frame (consecutive frames only)
                speed = np.hypot(own['x_body'].diff(), own['y_body'].diff()).to_numpy()

                # other larva's node closest to this larva's head
                other_x = np.column_stack([other[f'x_{p}'] for p in parts])
                other_y = np.column_stack([other[f'y_{p}'] for p in parts])
                head_d = np.hypot(other_x - own['x_head'].to_numpy()[:, None],
                                  other_y - own['y_head'].to_numpy()[:, None])
                k = np.argmin(np.where(np.isnan(head_d), np.inf, head_d), axis=1)
                idx = np.arange(len(frames))
                angle = approach_angle(own, other_x[idx, k], other_y[idx, k])
                angle_touched = approach_angle(own, other[f'x_{partner_node}'], other[f'y_{partner_node}'])

                event = pd.DataFrame({
                    'file': track_file,
                    'condition': condition,
                    'contact_frame': frame_0,
                    'frame': frames,
                    'rel_frame': frames - frame_0,
                    'track_id': track,
                    'initial_type': initial_type,
                    'own_node_at_0': own_node,
                    'partner_node_at_0': partner_node,
                    'own_present': own_present,
                    'both_present': both_present,
                    'touching': touching,
                    'current_type': current_type,
                    'speed': speed,
                    'dist_initial_nodes': dist_initial_nodes,
                    'min_dist': min_dist,
                    'approach_angle': np.asarray(angle, dtype=float),
                    'approach_angle_touched_node': np.asarray(angle_touched, dtype=float),
                })
                for c in cols:   # node coordinates (forward/backward crawling, turning, trajectories)
                    event[c] = own[c].to_numpy()
                rows.append(event.iloc[1:])   # drop the extra frame only used for speed

        result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

        suffix = f"_{self.shorten_duration}" if self.shorten_duration is not None else ""
        filename = f"post_first_interaction_{contact_threshold}mm_window{window}{suffix}.csv"
        result.to_csv(os.path.join(self.directory, filename), index=False)
        print(f"Saved post first interaction to: {os.path.join(self.directory, filename)}")

        return result




    # METHOD ETHOGRAMS: PER FILE AND PER FRAME - ARE THE LARVAE TOUCHING, WHICH NODES, HAS A LARVA LEFT
    # touching   = any node-node distance <= contact_threshold mm (same test as filtering_files)
    # touch_type = closest node pair on that frame: head_head, body_head, head_tail, body_body, body_tail, tail_tail
    # left       = Y when fewer than 2 larvae on that frame (after digging_mask, so digging counts as left)
    # run after digging_mask + conversion, and BEFORE filtering_files so files that never touched are included

    def ethograms(self, contact_threshold=1):

        parts = ['head', 'body', 'tail']
        # same order as the 3x3 node-node distances flattened below (larva 1 node x larva 2 node)
        pair_types = np.array(['_'.join(sorted([a, b])) for a in parts for b in parts], dtype=object)

        ethograms = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            if df.empty:
                print(f"No data for {track_file}")
                continue

            df = df.sort_values(['frame', 'track_id'])

            # every frame of the file, frames with no rows count as 0 larvae
            all_frames = np.arange(int(df['frame'].min()), int(df['frame'].max()) + 1)
            n_larvae = df.groupby('frame')['track_id'].nunique().reindex(all_frames, fill_value=0).to_numpy()

            eth = pd.DataFrame({
                'file': track_file,
                'frame': all_frames,
                'left': np.where(n_larvae < 2, 'Y', 'N'),
                'touching': 'N',
                'touch_type': pd.Series([None] * len(all_frames), dtype=object),
                'min_distance_mm': np.nan,
            })

            # only use frames where exactly two larvae are present
            row_counts = df.groupby('frame')['track_id'].transform('size')
            track_counts = df.groupby('frame')['track_id'].transform('nunique')
            df_two = df[(row_counts == 2) & (track_counts == 2)]

            if not df_two.empty:
                # sorted by frame then track_id, so rows alternate larva 1 / larva 2
                larva_1 = df_two.iloc[0::2]
                larva_2 = df_two.iloc[1::2]
                frames = larva_1['frame'].to_numpy()

                nodes_1 = np.stack([larva_1[[f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
                nodes_2 = np.stack([larva_2[[f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)

                dists = np.linalg.norm(nodes_1[:, :, None, :] - nodes_2[:, None, :, :], axis=3)
                dists = np.where(np.isfinite(dists), dists, np.inf).reshape(len(frames), 9)
                min_dist = dists.min(axis=1)
                min_idx = dists.argmin(axis=1)
                touching = min_dist <= contact_threshold

                rows = frames - all_frames[0]
                eth.loc[rows, 'min_distance_mm'] = np.where(np.isfinite(min_dist), min_dist, np.nan)
                eth.loc[rows, 'touching'] = np.where(touching, 'Y', 'N')
                eth.loc[rows, 'touch_type'] = np.where(touching, pair_types[min_idx], None)

            ethograms.append(eth)

        ethogram_df = pd.concat(ethograms, ignore_index=True) if ethograms else pd.DataFrame()

        suffix = f"_{self.shorten_duration}" if self.shorten_duration is not None else ""
        filename = f"ethogram_{contact_threshold}mm{suffix}.csv"
        ethogram_df.to_csv(os.path.join(self.directory, filename), index=False)
        print(f"Saved ethograms for {len(ethograms)} files to: {os.path.join(self.directory, filename)}")

        return ethogram_df




    def file_summary(self, cutoff_frame=3599):
        
        results = []

        for track_file in self.track_files:

            df = self.track_data[track_file].copy()

            video_name = track_file.replace(".tracks.feather", "")

            for track_id, track_df in df.groupby("track_id"):

                frames_present = sorted(track_df["frame"].unique())

                total_frames_present = len(frames_present)

                present_at_end = total_frames_present >= cutoff_frame

                left = total_frames_present < cutoff_frame


                came_back = False

                if left:
                    frame_diffs = np.diff(frames_present)
                    came_back = any(frame_diffs > 1)

                results.append({
                    "video_name": video_name,
                    "track": track_id,
                    "total_number_frames": total_frames_present,
                    "present_at_end": present_at_end,
                    "left": left,
                    "came_back": came_back
                })

        results_df = pd.DataFrame(results)

        save_path = os.path.join(self.directory, "file_summary.csv")
        results_df.to_csv(save_path, index=False)

        print(f"Saved file summary to: {save_path}")

        return results_df
    

    

    def larvae_present_over_time(self):

        data = []

        for track_file in self.track_files:
            df = self.track_data[track_file].copy()

            summary = (
                df.groupby("frame")["track_id"]
                .nunique()
                .reset_index(name="n_larvae_present")
            )

            summary["file"] = track_file
            data.append(summary)

        result = pd.concat(data, ignore_index=True)


        filename = f"larvae_present_over_time.csv"
        result.to_csv(os.path.join(self.directory, filename), index=False)

        return result
    

    # METHOD DISTANCE_FROM_CENTRE: CALCULATES DISTANCES FROM CENTRE COORDINATES 

    def distance_from_centre(self): 

        data = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            perimeter = match.get('perimeter_polygon')
            
            if perimeter is None:
                print(f"No perimeter polygon available for track file: {track_file}")
                continue

            centre_x, centre_y = perimeter.centroid.x, perimeter.centroid.y

            predictions = self.track_data[track_file]

            for index, row in predictions.iterrows():
                x, y = row['x_body'], row['y_body']
                distance = np.sqrt((centre_x - x)**2 + (centre_y - y)**2)

                data.append({'file': track_file, 'frame': row['frame'], 'track': row['track_id'], 'distance_from_centre': distance})

        df_distance_over_time = pd.DataFrame(data)

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"distance_from_centre{suffix}.csv"
    
        df_distance_over_time.to_csv(os.path.join(self.directory, filename), index=False)
        print(f'Distance over time saved: {df_distance_over_time}')

        return df_distance_over_time

    # METHOD EUCLIDEAN_DISTANCE: CALCULATES THE AVERAGE DISTANCE BETWEEN LARVAE ACCROSS FRAMES

    def euclidean_distance(self):

        data = []

        for track_file in self.track_files:
            track_data = self.track_data[track_file]


            for frame in track_data['frame'].unique():

                unique_frame =  track_data[track_data['frame'] == frame]

                # cdist function requires two 2-dimensional array-like objects as inputs
                # create an array of the coordinates for that specific frame
                    
                body_coordinates = unique_frame[['x_body', 'y_body']].to_numpy()

                # The cdist function computes the distance between every pair of points in the two arrays passed to it.

                distance = cdist(body_coordinates, body_coordinates, 'euclidean')

                np.fill_diagonal(distance, np.nan)

                # only calculate the distance if the frame has 2 or more tracks with coordinates
                # (< 2 tracks = no pair of larvae to measure, so the distance is NaN)
                n_tracks = np.sum(~np.isnan(body_coordinates).any(axis=1))
                if n_tracks >= 2:
                    average_distance = np.nanmean(distance)
                else:
                    average_distance = np.nan

                data.append({'time': frame, 'average_distance': average_distance, 'file': track_file})

        df = pd.DataFrame(data)
        df = df.sort_values(by=['time', 'file'], ascending=True)

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"euclidean_distances{suffix}.csv"
        df.to_csv(os.path.join(self.directory, filename), index=False)

        return df

    



    
    
    # METHOD SPEED: CALCULATES SPEED: 1) SPEED VALUES 2) SPEED OVER TIME 

    def speed(self):

        data = []

        for track_file in self.track_files:
            track_data = self.track_data[track_file]

            for track in track_data['track_id'].unique():
                track_unique = track_data[track_data['track_id'] == track]

                for i in range(len(track_unique) - 1):

                    row = track_unique.iloc[i]
                    next_row = track_unique.iloc[i+1]

                    distance = np.sqrt((row['x_body'] - next_row['x_body'])**2 + (row['y_body'] - next_row['y_body'])**2)

                    time1 = row['frame']
                    time2 = next_row['frame']

                    time = time2 - time1

                    if time > 2:
                        continue

                    speed_value = distance / time 

                    data.append({'time': time2, 'speed': speed_value, 'file': track_file, 'track': track})
    
        speed_over_time = pd.DataFrame(data)
        speed_over_time = speed_over_time.sort_values(by=['file', 'track', 'time'], ascending=True)

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"speed_over_time{suffix}.csv"

        speed_over_time.to_csv(os.path.join(self.directory, filename), index=False)

        return speed_over_time
    


    # METHOD ACCELERATION: 

    def acceleration(self):

        data = []

        for track_file in self.track_files:
            track_data = self.track_data[track_file]

            for track in track_data['track_id'].unique():
                track_unique = track_data[track_data['track_id'] == track]

                previous_speed = None
                previous_time = None

                for i in range(len(track_unique) - 1):

                    row = track_unique.iloc[i]
                    next_row = track_unique.iloc[i+1]

                    distance = np.sqrt((row['x_body'] - next_row['x_body'])**2 + (row['y_body'] - next_row['y_body'])**2)

                    time1 = row['frame']
                    time2 = next_row['frame']

                    time = time2 - time1
                    if time > 2:
                        continue

                    speed_value = distance / time 

                    if previous_speed is not None and previous_time is not None:
                        acceleration_value = (speed_value - previous_speed) / time 
                        data.append({'time': time2, 'acceleration': acceleration_value, 'file': track_file})

                    previous_speed = speed_value
                    previous_time = time
    

        acceleration_accross_time = pd.DataFrame(data)
        acceleration_accross_time = acceleration_accross_time.sort_values(by=['time'], ascending=True)

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"acceleration_accross_time{suffix}.csv"

        acceleration_accross_time.to_csv(os.path.join(self.directory, filename), index=False)
        return acceleration_accross_time
        
    
    # METHOD ENSEMBLE_MSD: CALCULATES SQUARED DISTANCE FOR EVERY POSITION FROM THE CENTROID COORDINATES
    
    def ensemble_msd(self):

        data = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            perimeter = match.get('perimeter_polygon')

            # Ensure the perimeter polygon is available
            if perimeter is None:
                print(f"No perimeter polygon available for track file: {track_file}")
                continue

            # Calculate the centroid of the perimeter polygon
            centre_x, centre_y = perimeter.centroid.x, perimeter.centroid.y

            track_data = self.track_data[track_file]

            for track_id in track_data['track_id'].unique():
                track_unique = track_data[track_data['track_id'] == track_id].sort_values(by=['frame']).reset_index(drop=True)

                for _, row in track_unique.iterrows():
                    squared_distance = (row['x_body'] - centre_x) ** 2 + (row['y_body'] - centre_y) ** 2
                    data.append({
                    'time': row['frame'], 
                    'squared_distance': squared_distance, 
                    'file': track_file
                })
                    
        # Create a DataFrame from the MSD data
        df = pd.DataFrame(data)
        df = df.sort_values(by=['time'], ascending=True)

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"ensemble_msd{suffix}.csv"

        # Save the DataFrame as a CSV file
        output_path = os.path.join(self.directory, filename)
        df.to_csv(output_path, index=False)
        print(f"Ensemble MSD saved to {output_path}")
        return df 






    # METHOD TIME_AVERAGE_MSD: 
      # taus given in list format e.g. list(range(1, 101, 1))

    def time_average_msd(self, taus):

        dfs = []

        # Iterate over track_data dictionary {'filename': dataframe}
        for filename, dataframe in self.track_data.items():
            # Add a new column to the dataframe with the filename
            dataframe['file'] = filename
            dfs.append(dataframe)

        # Concatenate the dataframes 
        df = pd.concat(dfs, ignore_index=True)

        df = df[["file", "track_id", "frame", "x_body", "y_body"]] # chose specific parts of the dataframe
 
        # one value per tau 
        def msd_per_tau(df, tau):

            squared_displacements = []

            grouped_data = df.groupby(['file', 'track_id'])

            # really dont get why you have to iterate in such a way ????
            for (file, track_id), unique_track in grouped_data:

                unique_track = unique_track.sort_values(by='frame').reset_index(drop=True)

                if len(unique_track) > tau:

                    initial_positions = unique_track[['x_body', 'y_body']].values[:-tau] # values up till tau as a NumPy array # positions from t to t-N-tau # represent starting points
                    tau_positions = unique_track[['x_body', 'y_body']].values[tau:] # values from tau onwards # t+tau to t-N # representing ending points 
                    disp = np.sum((tau_positions - initial_positions) ** 2, axis=1) # squared displacement for each pair
                    # # print(disp) 
                    # print(f"disp for tau={tau}: {disp}")
                    # print(type(disp))

                    squared_displacements.append(disp)  

            if squared_displacements:
            # Flatten the list of arrays into a single NumPy array
                flattened_displacements = np.concatenate(squared_displacements)

            # Filter out NaN and inf values
                valid_displacements = flattened_displacements[np.isfinite(flattened_displacements)]

                if valid_displacements.size > 0:
                    mean_disp = np.mean(valid_displacements)
                    return mean_disp


        msds = []
        for tau in taus:
            msd = msd_per_tau(df, tau)
            msds.append(msd)

        tau_msd_df = pd.DataFrame({'tau': taus, 'msd': msds})
        tau_msd_df = tau_msd_df.sort_values(by='tau', ascending=True)

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"time_average_msd{suffix}.csv"

        tau_msd_df.to_csv(os.path.join(self.directory, filename), index=False)
   
        return tau_msd_df #.dropna()
    
    # METHOD ANGLE: CALCULATES TRAJECTORY ANGLES: 1) TRAJECTORY ANGLE VALUES 2) TRAJECTORY ANGLE OVER TIME 
      # ANGLE INBETWEEN 2 VECTORS: TAIL-BODY AND BODY-HEAD 

    def angle(self):

        dfs = []
        # Iterate over track_data dictionary {'filename': dataframe}
        for filename, dataframe in self.track_data.items():
            # Add a new column to the dataframe with the filename
            dataframe['file'] = filename
            dfs.append(dataframe)

        # Concatenate the dataframes 
        df = pd.concat(dfs, ignore_index=True)

        grouped_data = df.groupby(['file', 'track_id'])
        
        # definition to calculate angle 
        def angle_calculator(vector_A, vector_B):

            # convert to an array for mathmatical ease 
            A = np.array(vector_A, dtype=np.float64)
            B = np.array(vector_B, dtype=np.float64)
            
            # Ensure there are no NaN values in the vectors and check for zero-length vectors
            if not np.isnan(A).any() and not np.isnan(B).any():
                # calculate magnitude of the vector
                magnitude_A = np.linalg.norm(A)
                magnitude_B = np.linalg.norm(B)
                
                # ensure magnitude =! 0
                if magnitude_A != 0 and magnitude_B != 0:
                    # Calculate the dot product
                    dot_product = np.dot(A, B)
                    
                    # cosθ
                    cos_theta = dot_product / (magnitude_A * magnitude_B)
                    cos_theta = np.clip(cos_theta, -1.0, 1.0)  # Ensure valid range for arccos
        
                    # θ in radians
                    theta_radians = np.arccos(cos_theta)
                    # θ in degrees
                    theta_degrees = np.degrees(theta_radians)
                    return theta_degrees
            
            return np.nan
        
        angles = []
        data = []

        # really dont get why you have to iterate in such a way ????
        for (file, track_id), unique_track in grouped_data:
            unique_track = unique_track.sort_values(by='frame').reset_index(drop=True)

            for i in range(len(unique_track) - 1):

                head = unique_track.iloc[i][['x_head', "y_head"]].values
                body = unique_track.iloc[i][['x_body', 'y_body']].values
                tail = unique_track.iloc[i][['x_tail', 'y_tail']].values

                HB = head - body
                BT = tail - body 

                angle = angle_calculator(HB, BT)

                frame = unique_track.iloc[i]['frame']
                # filename = track_unique.iloc[i]['file']

                angles.append(angle)
                data.append({'time': frame, 'angle': angle, 'file': file})
        

        angle_over_time = pd.DataFrame(data)
        angle_over_time = angle_over_time.sort_values(by=['time'], ascending=True)

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"angle_over_time{suffix}.csv"

        angle_over_time.to_csv(os.path.join(self.directory, filename), index=False)

        return angle_over_time  


    def trajectory(self, proximity_threshold=1, window=15):

        output_dir = os.path.join(self.directory, "trajectories")
        os.makedirs(output_dir, exist_ok=True)

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))
        colours = {
            0: "#1f77b4",  # nice blue for track 0
            1: "#7b2cbf",  # nice purple for track 1
        }

        def compute_min_distance(row_a, row_b):
            coords_a = {p: np.array([row_a[f'x_{p}'], row_a[f'y_{p}']], dtype=float) for p in parts}
            coords_b = {p: np.array([row_b[f'x_{p}'], row_b[f'y_{p}']], dtype=float) for p in parts}

            min_dist = np.inf
            min_pair = None

            for p1, p2 in interaction_pairs:
                dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                if dist < min_dist:
                    min_dist = dist
                    min_pair = (p1, p2)

            return min_dist, min_pair

        def first_no_contact_frame(df_a, df_b, common_frames, interaction_frame):
            for f in common_frames:
                if f <= interaction_frame:
                    continue

                row_a = df_a[df_a['frame'] == f]
                row_b = df_b[df_b['frame'] == f]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, _ = compute_min_distance(row_a.iloc[0], row_b.iloc[0])
                if min_dist > proximity_threshold:
                    return f

            return None

        def rotate_points(points, angle):
            rotation = np.array([
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)]
            ])
            return points @ rotation.T

        def temporal_colours(colour, n):
            base = np.array(plt.matplotlib.colors.to_rgb(colour))
            white = np.array([1, 1, 1], dtype=float)
            shades = []

            for i in range(n):
                if n == 1:
                    fade = 0
                else:
                    fade = i / (n - 1)

                shade = (base * (1 - fade * 0.7)) + (white * fade * 0.7)
                shades.append(shade)

            return shades

        def plot_temporal_head_path(ax, head, colour, linewidth=1.4, dot_size=9, label=None):
            head = np.asarray(head, dtype=float)
            valid = np.isfinite(head).all(axis=1)
            head = head[valid]

            if len(head) == 0:
                return

            dot_colours = temporal_colours(colour, len(head))

            if len(head) > 1:
                points = head.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                segment_colours = temporal_colours(colour, len(segments))
                line = LineCollection(
                    segments,
                    colors=segment_colours,
                    linewidths=linewidth,
                    label=label
                )
                ax.add_collection(line)

            ax.scatter(
                head[:, 0],
                head[:, 1],
                color=dot_colours,
                s=dot_size,
                alpha=0.9,
                edgecolors='none'
            )

        def transform_trajectory(rows_by_track, track_ids):
            start_rows = [
                rows_by_track[track_id].iloc[0]
                for track_id in track_ids
                if not rows_by_track[track_id].empty
            ]

            if len(start_rows) != 2:
                return None

            start_heads = np.array([
                [row['x_head'], row['y_head']]
                for row in start_rows
            ], dtype=float)
            origin = np.nanmean(start_heads, axis=0)

            early_vectors = []
            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').head(4)
                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float)
                if len(head_xy) > 1:
                    steps = head_xy[1:] - head_xy[:-1]
                    early_vectors.extend(steps[np.isfinite(steps).all(axis=1)])

            if early_vectors:
                mean_vector = np.nanmean(np.array(early_vectors), axis=0)
            else:
                mean_vector = np.array([0, 0], dtype=float)

            if np.linalg.norm(mean_vector) > 0:
                angle = (np.pi / 2) - np.arctan2(mean_vector[1], mean_vector[0])
            else:
                angle = 0

            transformed = {}

            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').copy()

                body_xy = rows[['x_body', 'y_body']].to_numpy(dtype=float) - origin
                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float) - origin

                body_xy = rotate_points(body_xy, angle)
                head_xy = rotate_points(head_xy, angle)

                transformed[track_id] = {
                    'frames': rows['frame'].to_numpy(),
                    'body': body_xy,
                    'head': head_xy,
                }

            track_0 = 0 if 0 in transformed else track_ids[0]
            track_0_head = transformed[track_0]['head']
            track_0_head = track_0_head[np.isfinite(track_0_head).all(axis=1)]

            if len(track_0_head) > 0 and track_0_head[0, 0] > 0:
                for track_id in transformed:
                    transformed[track_id]['body'][:, 0] *= -1
                    transformed[track_id]['head'][:, 0] *= -1

            all_points = []
            for track_id in track_ids:
                body_xy = transformed[track_id]['body']
                head_xy = transformed[track_id]['head']

                all_points.extend(body_xy[np.isfinite(body_xy).all(axis=1)])
                all_points.extend(head_xy[np.isfinite(head_xy).all(axis=1)])

            return transformed, all_points

        trajectories = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values('frame')

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df_a = df[df['track_id'] == track_ids[0]]
            df_b = df[df['track_id'] == track_ids[1]]

            common_frames = sorted(set(df_a['frame']).intersection(df_b['frame']))
            if not common_frames:
                continue

            interaction_number = 0
            next_allowed_frame = -np.inf

            for frame in common_frames:
                if frame < next_allowed_frame:
                    continue

                row_a = df_a[df_a['frame'] == frame]
                row_b = df_b[df_b['frame'] == frame]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, min_pair = compute_min_distance(row_a.iloc[0], row_b.iloc[0])

                if min_dist < proximity_threshold and set(min_pair) == {'head'}:
                    no_contact_frame = first_no_contact_frame(
                        df_a,
                        df_b,
                        common_frames,
                        frame
                    )

                    if no_contact_frame is None:
                        continue

                    interaction_number += 1
                    next_allowed_frame = no_contact_frame + window + 1
                    plot_frames = range(no_contact_frame, no_contact_frame + window + 1)

                    rows_by_track = {}
                    for track_id in track_ids:
                        rows = df[
                            (df['track_id'] == track_id) &
                            (df['frame'].isin(plot_frames))
                        ].copy()
                        rows_by_track[track_id] = rows

                    transformed = transform_trajectory(rows_by_track, track_ids)
                    if transformed is None:
                        continue

                    trajectory, all_points = transformed

                    trajectories.append({
                        'file': track_file,
                        'interaction_number': interaction_number,
                        'interaction_frame': frame,
                        'no_contact_frame': no_contact_frame,
                        'track_ids': track_ids,
                        'trajectory': trajectory,
                        'all_points': all_points,
                    })

        if not trajectories:
            print(f"No head-head trajectories found in {self.directory}")
            return pd.DataFrame()

        all_points = []
        for item in trajectories:
            all_points.extend(item['all_points'])

        all_points = np.array(all_points, dtype=float)
        all_points = all_points[np.isfinite(all_points).all(axis=1)]

        if len(all_points) == 0:
            axis_limit = 1
        else:
            axis_limit = np.nanmax(np.abs(all_points))
            axis_limit = max(axis_limit * 1.15, 1)

        def plot_one_axis(ax, item, show_labels=False):
            for track_id in item['track_ids']:
                colour = colours.get(track_id, "#333333")
                trajectory = item['trajectory'][track_id]
                head = trajectory['head']

                plot_temporal_head_path(ax, head, colour)

            ax.axhline(0, color="#dddddd", linewidth=0.8)
            ax.axvline(0, color="#dddddd", linewidth=0.8)
            ax.set_xlim(-axis_limit, axis_limit)
            ax.set_ylim(-axis_limit, axis_limit)
            ax.set_aspect('equal', adjustable='box')
            ax.grid(True, color="#eeeeee", linewidth=0.6)
            if show_labels:
                ax.set_xlabel("x")
                ax.set_ylabel("y")
            else:
                ax.set_xticklabels([])
                ax.set_yticklabels([])
            ax.set_title(
                f"{item['file']}\n"
                f"int {item['interaction_number']} | "
                f"c {item['interaction_frame']} | "
                f"nc {item['no_contact_frame']}",
                fontsize=5
            )

        def add_empty_page(pdf, title):
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                title,
                ha="center",
                va="center",
                fontsize=9
            )
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        def write_grid_pdf(pdf_path, items, empty_title, plots_per_page=25):
            with PdfPages(pdf_path) as pdf:
                if not items:
                    add_empty_page(pdf, empty_title)
                    return

                for start in range(0, len(items), plots_per_page):
                    page_items = items[start:start + plots_per_page]
                    fig, axes = plt.subplots(5, 5, figsize=(11, 11))
                    axes = axes.flatten()

                    for ax, item in zip(axes, page_items):
                        plot_one_axis(ax, item)

                    for ax in axes[len(page_items):]:
                        ax.axis("off")

                    fig.tight_layout()
                    pdf.savefig(fig)
                    plt.close(fig)

        def mean_track_xy(items, track_id, node):
            max_len = window + 1
            xs = []
            ys = []

            for item in items:
                if track_id not in item['trajectory']:
                    continue

                xy = item['trajectory'][track_id][node]
                x = np.full(max_len, np.nan)
                y = np.full(max_len, np.nan)
                n = min(len(xy), max_len)

                if n > 0:
                    x[:n] = xy[:n, 0]
                    y[:n] = xy[:n, 1]

                xs.append(x)
                ys.append(y)

            if not xs:
                return None

            return np.column_stack((
                np.nanmean(np.array(xs), axis=0),
                np.nanmean(np.array(ys), axis=0)
            ))

        def mean_sd_track_xy(items, track_id, node):
            max_len = window + 1
            xs = []
            ys = []

            for item in items:
                if track_id not in item['trajectory']:
                    continue

                xy = item['trajectory'][track_id][node]
                x = np.full(max_len, np.nan)
                y = np.full(max_len, np.nan)
                n = min(len(xy), max_len)

                if n > 0:
                    x[:n] = xy[:n, 0]
                    y[:n] = xy[:n, 1]

                xs.append(x)
                ys.append(y)

            if not xs:
                return None

            xs = np.array(xs, dtype=float)
            ys = np.array(ys, dtype=float)
            return {
                'mean': np.column_stack((
                    np.nanmean(xs, axis=0),
                    np.nanmean(ys, axis=0)
                )),
                'sd_x': np.nanstd(xs, axis=0),
                'sd_y': np.nanstd(ys, axis=0),
            }

        def write_mean_pdf(pdf_path, items, title, node):
            with PdfPages(pdf_path) as pdf:
                if not items:
                    add_empty_page(pdf, f"No {node} trajectories for {title}")
                    return

                fig, ax = plt.subplots(figsize=(4.8, 4.8))
                track_ids = sorted({
                    track_id
                    for item in items
                    for track_id in item['track_ids']
                })
                legend_handles = []
                mean_points = []

                for track_id in track_ids:
                    colour = colours.get(track_id, "#333333")
                    node_mean = mean_track_xy(items, track_id, node)

                    if node_mean is None:
                        continue

                    mean_points.extend(node_mean[np.isfinite(node_mean).all(axis=1)])

                    plot_temporal_head_path(
                        ax,
                        node_mean,
                        colour,
                        linewidth=2.5,
                        dot_size=22,
                        label=f"track {track_id} {node} mean"
                    )
                    legend_handles.append(Line2D(
                        [0],
                        [0],
                        color=colour,
                        marker='o',
                        linewidth=2.5,
                        markersize=5,
                        label=f"track {track_id} head mean"
                    ))

                ax.axhline(0, color="#dddddd", linewidth=0.8)
                ax.axvline(0, color="#dddddd", linewidth=0.8)
                mean_points = np.array(mean_points, dtype=float)
                if len(mean_points) == 0:
                    mean_axis_limit = 1
                else:
                    mean_axis_limit = np.nanmax(np.abs(mean_points))
                    mean_axis_limit = max(mean_axis_limit * 1.35, 0.25)

                ax.set_xlim(-mean_axis_limit, mean_axis_limit)
                ax.set_ylim(-mean_axis_limit, mean_axis_limit)
                ax.set_aspect('equal', adjustable='box')
                ax.grid(True, color="#eeeeee", linewidth=0.6)
                ax.set_xlabel("x, rotated and centred")
                ax.set_ylabel("y, rotated and centred")
                ax.set_title(f"{title} mean trajectories\nn = {len(items)}", fontsize=9)
                ax.legend(handles=legend_handles, fontsize=7, loc="upper right", frameon=False)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        def write_mean_with_trace_pdf(pdf_path, items, title):
            with PdfPages(pdf_path) as pdf:
                if not items:
                    add_empty_page(pdf, f"No trajectories for {title}")
                    return

                fig, ax = plt.subplots(figsize=(4.8, 4.8))
                track_ids = sorted({
                    track_id
                    for item in items
                    for track_id in item['track_ids']
                })
                legend_handles = []
                plotted_points = []

                for track_id in track_ids:
                    colour = colours.get(track_id, "#333333")

                    for item in items:
                        if track_id not in item['trajectory']:
                            continue

                        head = np.asarray(item['trajectory'][track_id]['head'], dtype=float)
                        valid = np.isfinite(head).all(axis=1)
                        head = head[valid]

                        if len(head) == 0:
                            continue

                        plotted_points.extend(head)
                        ax.plot(
                            head[:, 0],
                            head[:, 1],
                            color=colour,
                            linewidth=0.45,
                            alpha=0.12,
                            zorder=1
                        )

                    head_mean = mean_track_xy(items, track_id, 'head')

                    if head_mean is None:
                        continue

                    plotted_points.extend(head_mean[np.isfinite(head_mean).all(axis=1)])

                    plot_temporal_head_path(
                        ax,
                        head_mean,
                        colour,
                        linewidth=2.5,
                        dot_size=22,
                        label=f"track {track_id} head mean"
                    )
                    legend_handles.append(Line2D(
                        [0],
                        [0],
                        color=colour,
                        marker='o',
                        linewidth=2.5,
                        markersize=5,
                        label=f"track {track_id} head mean"
                    ))

                ax.axhline(0, color="#dddddd", linewidth=0.8)
                ax.axvline(0, color="#dddddd", linewidth=0.8)
                plotted_points = np.array(plotted_points, dtype=float)
                if len(plotted_points) == 0:
                    trace_axis_limit = 1
                else:
                    trace_axis_limit = np.nanmax(np.abs(plotted_points))
                    trace_axis_limit = max(trace_axis_limit * 1.35, 0.25)

                ax.set_xlim(-trace_axis_limit, trace_axis_limit)
                ax.set_ylim(-trace_axis_limit, trace_axis_limit)
                ax.set_aspect('equal', adjustable='box')
                ax.grid(True, color="#eeeeee", linewidth=0.6)
                ax.set_xlabel("x, rotated and centred")
                ax.set_ylabel("y, rotated and centred")
                ax.set_title(f"{title} mean trajectories with traces\nn = {len(items)}", fontsize=9)
                ax.legend(handles=legend_handles, fontsize=7, loc="upper right", frameon=False)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        def write_mean_sd_pdf(pdf_path, items, title):
            with PdfPages(pdf_path) as pdf:
                if not items:
                    add_empty_page(pdf, f"No trajectories for {title}")
                    return

                fig, ax = plt.subplots(figsize=(4.8, 4.8))
                track_ids = sorted({
                    track_id
                    for item in items
                    for track_id in item['track_ids']
                })
                legend_handles = []
                plotted_points = []

                for track_id in track_ids:
                    colour = colours.get(track_id, "#333333")
                    stats = mean_sd_track_xy(items, track_id, 'head')

                    if stats is None:
                        continue

                    head_mean = stats['mean']
                    valid = np.isfinite(head_mean).all(axis=1)
                    plotted_points.extend(head_mean[valid])

                    sd_points = np.column_stack((
                        head_mean[:, 0] + stats['sd_x'],
                        head_mean[:, 0] - stats['sd_x'],
                        head_mean[:, 1] + stats['sd_y'],
                        head_mean[:, 1] - stats['sd_y'],
                    ))
                    plotted_points.extend(sd_points[np.isfinite(sd_points).all(axis=1)][:, [0, 2]])
                    plotted_points.extend(sd_points[np.isfinite(sd_points).all(axis=1)][:, [1, 3]])

                    every = max(1, window // 12)
                    error_idx = np.where(valid)[0][::every]
                    ax.errorbar(
                        head_mean[error_idx, 0],
                        head_mean[error_idx, 1],
                        xerr=stats['sd_x'][error_idx],
                        yerr=stats['sd_y'][error_idx],
                        fmt='none',
                        ecolor=colour,
                        elinewidth=0.7,
                        alpha=0.22,
                        capsize=0,
                        zorder=1
                    )

                    plot_temporal_head_path(
                        ax,
                        head_mean,
                        colour,
                        linewidth=2.5,
                        dot_size=22,
                        label=f"track {track_id} head mean"
                    )
                    legend_handles.append(Line2D(
                        [0],
                        [0],
                        color=colour,
                        marker='o',
                        linewidth=2.5,
                        markersize=5,
                        label=f"track {track_id} head mean +/- SD"
                    ))

                ax.axhline(0, color="#dddddd", linewidth=0.8)
                ax.axvline(0, color="#dddddd", linewidth=0.8)
                plotted_points = np.array(plotted_points, dtype=float)
                if len(plotted_points) == 0:
                    axis_limit = 1
                else:
                    axis_limit = np.nanmax(np.abs(plotted_points))
                    axis_limit = max(axis_limit * 1.15, 0.25)

                ax.set_xlim(-axis_limit, axis_limit)
                ax.set_ylim(-axis_limit, axis_limit)
                ax.set_aspect('equal', adjustable='box')
                ax.grid(True, color="#eeeeee", linewidth=0.6)
                ax.set_xlabel("x, rotated and centred")
                ax.set_ylabel("y, rotated and centred")
                ax.set_title(f"{title} mean trajectories +/- SD\nn = {len(items)}", fontsize=9)
                ax.legend(handles=legend_handles, fontsize=7, loc="upper right", frameon=False)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        window_prefix = f"window{window}_"
        first_pdf_name = f"{window_prefix}first.pdf"
        other_pdf_name = f"{window_prefix}other.pdf"

        first_pdf = os.path.join(output_dir, first_pdf_name)
        other_pdf = os.path.join(output_dir, other_pdf_name)
        first_mean_pdf = os.path.join(output_dir, f"{window_prefix}first_mean.pdf")
        other_mean_pdf = os.path.join(output_dir, f"{window_prefix}other_mean.pdf")
        first_mean_withtrace_pdf = os.path.join(output_dir, f"{window_prefix}first_mean_withtrace.pdf")
        other_mean_withtrace_pdf = os.path.join(output_dir, f"{window_prefix}other_mean_withtrace.pdf")
        all_mean_pdf = os.path.join(output_dir, f"{window_prefix}all_mean.pdf")
        first_mean_sd_pdf = os.path.join(output_dir, f"{window_prefix}first_mean_sd.pdf")
        all_mean_sd_pdf = os.path.join(output_dir, f"{window_prefix}all_mean_sd.pdf")

        first_contact_cutoff_frame = 1200

        def trajectory_group(item):
            if (
                item['interaction_number'] == 1
                and item['interaction_frame'] < first_contact_cutoff_frame
            ):
                return 'first'
            if item['interaction_number'] > 1:
                return 'other'
            return 'excluded_first_after_cutoff'

        first_trajectories = [item for item in trajectories if trajectory_group(item) == 'first']
        other_trajectories = [item for item in trajectories if trajectory_group(item) == 'other']

        write_grid_pdf(first_pdf, first_trajectories, "No first head-head trajectories found")
        write_grid_pdf(other_pdf, other_trajectories, "No later head-head trajectories found")
        write_mean_pdf(first_mean_pdf, first_trajectories, "first")
        write_mean_pdf(other_mean_pdf, other_trajectories, "other")
        write_mean_with_trace_pdf(first_mean_withtrace_pdf, first_trajectories, "first")
        write_mean_with_trace_pdf(other_mean_withtrace_pdf, other_trajectories, "other")
        write_mean_pdf(all_mean_pdf, trajectories, "all")
        write_mean_sd_pdf(first_mean_sd_pdf, first_trajectories, "first")
        write_mean_sd_pdf(all_mean_sd_pdf, trajectories, "all")

        summary = pd.DataFrame([
            {
                'file': item['file'],
                'interaction_number': item['interaction_number'],
                'interaction_frame': item['interaction_frame'],
                'no_contact_frame': item['no_contact_frame'],
                'trajectory_group': trajectory_group(item),
                'pdf': (
                    first_pdf_name if trajectory_group(item) == 'first'
                    else other_pdf_name if trajectory_group(item) == 'other'
                    else ''
                ),
            }
            for item in trajectories
        ])

        summary.to_csv(
            os.path.join(output_dir, f"{window_prefix}trajectory_summary.csv"),
            index=False
        )
        return summary

    def trajectory_figures(self, proximity_threshold=1, window=10):

        output_dir = "/Users/cochral/repos/behavioural-analysis/plots/lrs_paper/fed-starved/trajectories"
        os.makedirs(output_dir, exist_ok=True)

        path_parts = os.path.normpath(self.directory).split(os.sep)
        condition_label = "-".join(path_parts[-2:])
        condition = os.path.basename(os.path.normpath(self.directory))

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))
        colours = {
            0: "#1f77b4",
            1: "#7b2cbf",
        }

        if condition == "fed-fed":
            colours = {
                0: "#0B5D2A", #2F5597
                1: "#0B5D2A", #2F5597
            }

        if condition == "starved-starved":
            colours = {
                0: "#edb700", #9E2F35
                1: "#edb700", #9E2F35
            }

        if condition == "fed-starved":
            colours = {
                0: "#edb700", #F3D00E 
                1: "#0B5D2A", #0B5D2A
            }

        def compute_min_distance(row_a, row_b):
            coords_a = {p: np.array([row_a[f'x_{p}'], row_a[f'y_{p}']], dtype=float) for p in parts}
            coords_b = {p: np.array([row_b[f'x_{p}'], row_b[f'y_{p}']], dtype=float) for p in parts}

            min_dist = np.inf
            min_pair = None

            for p1, p2 in interaction_pairs:
                dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                if dist < min_dist:
                    min_dist = dist
                    min_pair = (p1, p2)

            return min_dist, min_pair

        def first_no_contact_frame(df_a, df_b, common_frames, interaction_frame):
            for f in common_frames:
                if f <= interaction_frame:
                    continue

                row_a = df_a[df_a['frame'] == f]
                row_b = df_b[df_b['frame'] == f]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, _ = compute_min_distance(row_a.iloc[0], row_b.iloc[0])
                if min_dist > proximity_threshold:
                    return f

            return None

        def rotate_points(points, angle):
            rotation = np.array([
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)]
            ])
            return points @ rotation.T

        def first_valid_point(points):
            points = np.asarray(points, dtype=float).copy()
            valid = np.isfinite(points).all(axis=1)

            if valid.any():
                return points[np.where(valid)[0][0]]

            return None

        def register_to_origin(points, origin):
            points = np.asarray(points, dtype=float).copy()

            if origin is not None:
                points -= origin

            return points

        def temporal_colours(colour, n):
            base = np.array(plt.matplotlib.colors.to_rgb(colour))
            white = np.array([1, 1, 1], dtype=float)
            shades = []

            for i in range(n):
                fade = 0 if n == 1 else i / (n - 1)
                shade = (base * (1 - fade * 0.55)) + (white * fade * 0.55)
                shades.append(shade)

            return shades

        def plot_clean_axes(ax):
            ax.grid(False)

            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(True)
            ax.spines['bottom'].set_visible(True)

        def plot_temporal_path(ax, xy, colour, linewidth=2.5, dot_size=40, alpha=0.9, zorder=2):
            xy = np.asarray(xy, dtype=float)
            valid = np.isfinite(xy).all(axis=1)
            xy = xy[valid]

            if len(xy) == 0:
                return

            dot_colours = temporal_colours(colour, len(xy))

            if len(xy) > 1:
                points = xy.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                line = LineCollection(
                    segments,
                    colors=temporal_colours(colour, len(segments)),
                    linewidths=linewidth,
                    alpha=alpha,
                    zorder=zorder
                )
                ax.add_collection(line)

            ax.scatter(
                xy[:, 0],
                xy[:, 1],
                color=dot_colours,
                s=dot_size,
                alpha=alpha,
                edgecolors='none',
                zorder=zorder + 1
            )

        def transform_trajectory(rows_by_track, track_ids):
            start_rows = [
                rows_by_track[track_id].iloc[0]
                for track_id in track_ids
                if not rows_by_track[track_id].empty
            ]

            if len(start_rows) != 2:
                return None

            start_heads = np.array([
                [row['x_head'], row['y_head']]
                for row in start_rows
            ], dtype=float)
            origin = np.nanmean(start_heads, axis=0)

            early_vectors = []
            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').head(4)
                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float)
                if len(head_xy) > 1:
                    steps = head_xy[1:] - head_xy[:-1]
                    early_vectors.extend(steps[np.isfinite(steps).all(axis=1)])

            if early_vectors:
                mean_vector = np.nanmean(np.array(early_vectors), axis=0)
            else:
                mean_vector = np.array([0, 0], dtype=float)

            if np.linalg.norm(mean_vector) > 0:
                angle = (np.pi / 2) - np.arctan2(mean_vector[1], mean_vector[0])
            else:
                angle = 0

            transformed = {}

            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').copy()

                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float) - origin

                head_xy = rotate_points(head_xy, angle)

                transformed[track_id] = {
                    'head': head_xy,
                }

            track_0 = 0 if 0 in transformed else track_ids[0]
            track_0_head = transformed[track_0]['head']
            track_0_head = track_0_head[np.isfinite(track_0_head).all(axis=1)]

            if len(track_0_head) > 0 and track_0_head[0, 0] > 0:
                for track_id in transformed:
                    transformed[track_id]['head'][:, 0] *= -1

            head_by_track = {}

            for track_id in track_ids:
                head_origin = first_valid_point(transformed[track_id]['head'])
                head_by_track[track_id] = register_to_origin(transformed[track_id]['head'], head_origin)

            return head_by_track

        first_trajectories = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values('frame')

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df_a = df[df['track_id'] == track_ids[0]]
            df_b = df[df['track_id'] == track_ids[1]]

            common_frames = sorted(set(df_a['frame']).intersection(df_b['frame']))
            if not common_frames:
                continue

            interaction_number = 0
            next_allowed_frame = -np.inf

            for frame in common_frames:
                if frame < next_allowed_frame:
                    continue

                row_a = df_a[df_a['frame'] == frame]
                row_b = df_b[df_b['frame'] == frame]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, min_pair = compute_min_distance(row_a.iloc[0], row_b.iloc[0])

                if min_dist < proximity_threshold and set(min_pair) == {'head'}:
                    no_contact_frame = first_no_contact_frame(
                        df_a,
                        df_b,
                        common_frames,
                        frame
                    )

                    if no_contact_frame is None:
                        continue

                    interaction_number += 1
                    next_allowed_frame = no_contact_frame + window + 1
                    plot_frames = range(no_contact_frame, no_contact_frame + window + 1)

                    rows_by_track = {}
                    for track_id in track_ids:
                        rows = df[
                            (df['track_id'] == track_id) &
                            (df['frame'].isin(plot_frames))
                        ].copy()
                        rows_by_track[track_id] = rows

                    trajectory = transform_trajectory(rows_by_track, track_ids)
                    if trajectory is None:
                        continue

                    if interaction_number == 1 and frame < 3600: #CHANGE HERE
                        first_trajectories.append({
                            'track_ids': track_ids,
                            'head': trajectory,
                        })

        def add_empty_page(pdf, title):
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.axis("off")
            ax.text(0.5, 0.5, title, ha="center", va="center", fontsize=9)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        def mean_track_head(items, track_id):
            max_len = window + 1
            xs = []
            ys = []

            for item in items:
                if track_id not in item['head']:
                    continue

                xy = item['head'][track_id]
                x = np.full(max_len, np.nan)
                y = np.full(max_len, np.nan)
                n = min(len(xy), max_len)

                if n > 0:
                    x[:n] = xy[:n, 0]
                    y[:n] = xy[:n, 1]

                xs.append(x)
                ys.append(y)

            if not xs:
                return None

            mean_xy = np.column_stack((
                np.nanmean(np.array(xs), axis=0),
                np.nanmean(np.array(ys), axis=0)
            ))
            return register_to_origin(mean_xy, first_valid_point(mean_xy))

        pdf_path = os.path.join(output_dir, f"{condition_label}.pdf")

        with PdfPages(pdf_path) as pdf:
            if not first_trajectories:
                add_empty_page(pdf, "No first head trajectories found")
            else:
                fig, ax = plt.subplots(figsize=(4.8, 4.8))
                track_ids = sorted({
                    track_id
                    for item in first_trajectories
                    for track_id in item['track_ids']
                })
                legend_handles = []

                for track_id in track_ids:
                    colour = colours.get(track_id, "#333333")

                    for item in first_trajectories:
                        if track_id not in item['head']:
                            continue

                        xy = np.asarray(item['head'][track_id], dtype=float)
                        xy = xy[np.isfinite(xy).all(axis=1)]
                        if len(xy) == 0:
                            continue

                        ax.plot(
                            xy[:, 0],
                            xy[:, 1],
                            color=colour,
                            linewidth=1,
                            alpha=0.3,
                            zorder=1
                        )

                    mean_xy = mean_track_head(first_trajectories, track_id)
                    if mean_xy is None:
                        continue

                    plot_temporal_path(ax, mean_xy, colour)
                    legend_handles.append(Line2D(
                        [0],
                        [0],
                        color=colour,
                        marker='o',
                        linewidth=2.5,
                        markersize=5,
                        label=f"track {track_id} head mean"
                    ))

                ax.set_xlim(-15, 15)
                ax.set_ylim(-15, 15)
                ax.set_aspect('equal', adjustable='box')
                plot_clean_axes(ax)
                ax.set_xlabel("x, rotated and registered")
                ax.set_ylabel("y, rotated and registered")
                ax.set_title(f"first head mean trajectories with traces\nn = {len(first_trajectories)}", fontsize=9)
                ax.legend(handles=legend_handles, fontsize=7, loc="upper right", frameon=False)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        return None


    def trajectories_before_figures(self, proximity_threshold=1.5, window=60):

        output_dir = "/Users/cochral/repos/behavioural-analysis/plots/lrs_paper/fed-starved/trajectories"
        os.makedirs(output_dir, exist_ok=True)

        path_parts = os.path.normpath(self.directory).split(os.sep)
        condition_label = "-".join(path_parts[-2:])
        condition = os.path.basename(os.path.normpath(self.directory))

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))
        colours = {
            0: "#1f77b4",
            1: "#7b2cbf",
        }

        if condition == "fed-fed":
            colours = {
                0: "#2F5597",
                1: "#2F5597",
            }

        if condition == "starved-starved":
            colours = {
                0: "#9E2F35",
                1: "#9E2F35",
            }

        if condition == "fed-starved":
            colours = {
                0: "#F3D00E", #FDDA0D
                1: "#0B5D2A",
            }

        def compute_min_distance(row_a, row_b):
            coords_a = {p: np.array([row_a[f'x_{p}'], row_a[f'y_{p}']], dtype=float) for p in parts}
            coords_b = {p: np.array([row_b[f'x_{p}'], row_b[f'y_{p}']], dtype=float) for p in parts}

            min_dist = np.inf
            min_pair = None

            for p1, p2 in interaction_pairs:
                dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                if dist < min_dist:
                    min_dist = dist
                    min_pair = (p1, p2)

            return min_dist, min_pair

        def first_no_contact_frame(df_a, df_b, common_frames, interaction_frame):
            for f in common_frames:
                if f <= interaction_frame:
                    continue

                row_a = df_a[df_a['frame'] == f]
                row_b = df_b[df_b['frame'] == f]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, _ = compute_min_distance(row_a.iloc[0], row_b.iloc[0])
                if min_dist > proximity_threshold:
                    return f

            return None

        def rotate_points(points, angle):
            rotation = np.array([
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)]
            ])
            return points @ rotation.T

        def first_valid_point(points):
            points = np.asarray(points, dtype=float).copy()
            valid = np.isfinite(points).all(axis=1)

            if valid.any():
                return points[np.where(valid)[0][0]]

            return None

        def last_valid_point(points):
            points = np.asarray(points, dtype=float).copy()
            valid = np.isfinite(points).all(axis=1)

            if valid.any():
                return points[np.where(valid)[0][-1]]

            return None

        def register_to_origin(points, origin):
            points = np.asarray(points, dtype=float).copy()

            if origin is not None:
                points -= origin

            return points

        def temporal_colours(colour, n):
            base = np.array(plt.matplotlib.colors.to_rgb(colour))
            white = np.array([1, 1, 1], dtype=float)
            shades = []

            for i in range(n):
                fade = 0 if n == 1 else i / (n - 1)
                shade = (base * (1 - fade * 0.7)) + (white * fade * 0.7)
                shades.append(shade)

            return shades

        def plot_clean_axes(ax):
            ax.grid(False)

            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(True)
            ax.spines['bottom'].set_visible(True)

        def plot_temporal_path(ax, xy, colour, linewidth=2.5, dot_size=10, alpha=0.9, zorder=2):
            xy = np.asarray(xy, dtype=float)
            valid = np.isfinite(xy).all(axis=1)
            xy = xy[valid]

            if len(xy) == 0:
                return

            dot_colours = temporal_colours(colour, len(xy))

            if len(xy) > 1:
                points = xy.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                line = LineCollection(
                    segments,
                    colors=temporal_colours(colour, len(segments)),
                    linewidths=linewidth,
                    alpha=alpha,
                    zorder=zorder
                )
                ax.add_collection(line)

            ax.scatter(
                xy[:, 0],
                xy[:, 1],
                color=dot_colours,
                s=dot_size,
                alpha=alpha,
                edgecolors='none',
                zorder=zorder + 1
            )

        def transform_trajectory(rows_by_track, track_ids):
            start_rows = [
                rows_by_track[track_id].iloc[0]
                for track_id in track_ids
                if not rows_by_track[track_id].empty
            ]

            if len(start_rows) != 2:
                return None

            start_heads = np.array([
                [row['x_head'], row['y_head']]
                for row in start_rows
            ], dtype=float)
            origin = np.nanmean(start_heads, axis=0)

            early_vectors = []
            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').head(4)
                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float)
                if len(head_xy) > 1:
                    steps = head_xy[1:] - head_xy[:-1]
                    early_vectors.extend(steps[np.isfinite(steps).all(axis=1)])

            if early_vectors:
                mean_vector = np.nanmean(np.array(early_vectors), axis=0)
            else:
                mean_vector = np.array([0, 0], dtype=float)

            if np.linalg.norm(mean_vector) > 0:
                angle = (np.pi / 2) - np.arctan2(mean_vector[1], mean_vector[0])
            else:
                angle = 0

            transformed = {}

            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').copy()
                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float) - origin
                head_xy = rotate_points(head_xy, angle)
                transformed[track_id] = {
                    'head': head_xy,
                }

            track_0 = 0 if 0 in transformed else track_ids[0]
            track_0_head = transformed[track_0]['head']
            track_0_head = track_0_head[np.isfinite(track_0_head).all(axis=1)]

            if len(track_0_head) > 0 and track_0_head[0, 0] > 0:
                for track_id in transformed:
                    transformed[track_id]['head'][:, 0] *= -1

            head_by_track = {}

            for track_id in track_ids:
                head_origin = last_valid_point(transformed[track_id]['head'])
                head_by_track[track_id] = register_to_origin(transformed[track_id]['head'], head_origin)

            return head_by_track

        first_trajectories = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values('frame')

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df_a = df[df['track_id'] == track_ids[0]]
            df_b = df[df['track_id'] == track_ids[1]]

            common_frames = sorted(set(df_a['frame']).intersection(df_b['frame']))
            if not common_frames:
                continue

            interaction_number = 0
            next_allowed_frame = -np.inf

            for frame in common_frames:
                if frame < next_allowed_frame:
                    continue

                row_a = df_a[df_a['frame'] == frame]
                row_b = df_b[df_b['frame'] == frame]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, min_pair = compute_min_distance(row_a.iloc[0], row_b.iloc[0])

                if min_dist < proximity_threshold and set(min_pair) == {'head'}:
                    no_contact_frame = first_no_contact_frame(
                        df_a,
                        df_b,
                        common_frames,
                        frame
                    )

                    if no_contact_frame is None:
                        continue

                    interaction_number += 1
                    next_allowed_frame = no_contact_frame + 1
                    plot_frames = range(frame - window, frame + 1)

                    rows_by_track = {}
                    for track_id in track_ids:
                        rows = df[
                            (df['track_id'] == track_id) &
                            (df['frame'].isin(plot_frames))
                        ].copy()
                        rows_by_track[track_id] = rows

                    trajectory = transform_trajectory(rows_by_track, track_ids)
                    if trajectory is None:
                        continue

                    if interaction_number == 1 and frame < 1200:
                        first_trajectories.append({
                            'track_ids': track_ids,
                            'head': trajectory,
                        })

        def add_empty_page(pdf, title):
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.axis("off")
            ax.text(0.5, 0.5, title, ha="center", va="center", fontsize=9)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        def mean_track_head(items, track_id):
            max_len = window + 1
            xs = []
            ys = []

            for item in items:
                if track_id not in item['head']:
                    continue

                xy = item['head'][track_id]
                x = np.full(max_len, np.nan)
                y = np.full(max_len, np.nan)
                n = min(len(xy), max_len)

                if n > 0:
                    x[:n] = xy[:n, 0]
                    y[:n] = xy[:n, 1]

                xs.append(x)
                ys.append(y)

            if not xs:
                return None

            mean_xy = np.column_stack((
                np.nanmean(np.array(xs), axis=0),
                np.nanmean(np.array(ys), axis=0)
            ))
            return register_to_origin(mean_xy, last_valid_point(mean_xy))

        pdf_path = os.path.join(output_dir, f"before_{condition_label}.pdf")

        with PdfPages(pdf_path) as pdf:
            if not first_trajectories:
                add_empty_page(pdf, "No first head trajectories before contact found")
            else:
                fig, ax = plt.subplots(figsize=(4.8, 4.8))
                track_ids = sorted({
                    track_id
                    for item in first_trajectories
                    for track_id in item['track_ids']
                })
                legend_handles = []

                for track_id in track_ids:
                    colour = colours.get(track_id, "#333333")

                    for item in first_trajectories:
                        if track_id not in item['head']:
                            continue

                        xy = np.asarray(item['head'][track_id], dtype=float)
                        xy = xy[np.isfinite(xy).all(axis=1)]
                        if len(xy) == 0:
                            continue

                        ax.plot(
                            xy[:, 0],
                            xy[:, 1],
                            color=colour,
                            linewidth=1,
                            alpha=0.5,
                            zorder=1
                        )

                    mean_xy = mean_track_head(first_trajectories, track_id)
                    if mean_xy is None:
                        continue

                    plot_temporal_path(ax, mean_xy, colour)
                    legend_handles.append(Line2D(
                        [0],
                        [0],
                        color=colour,
                        marker='o',
                        linewidth=2.5,
                        markersize=5,
                        label=f"track {track_id} head mean"
                    ))

                # ax.set_xlim(-60, 60) # gh
                # ax.set_ylim(-60, 60) # gh
                ax.set_xlim(-80, 80) # si
                ax.set_ylim(-80, 80) # si
                ax.set_aspect('equal', adjustable='box')
                plot_clean_axes(ax)
                ax.set_xlabel("x, rotated and registered")
                ax.set_ylabel("y, rotated and registered")
                ax.set_title(f"first head mean trajectories before contact\nn = {len(first_trajectories)}", fontsize=9)
                ax.legend(handles=legend_handles, fontsize=7, loc="upper right", frameon=False)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        return None


    def trajectory_2(
        self,
        proximity_threshold=1,
        window=15,
        output_dir=None
    ):

        if output_dir is None:
            output_dir = os.path.join(self.directory, "trajectories")
        os.makedirs(output_dir, exist_ok=True)

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))
        colours = {
            0: "#1f77b4",
            1: "#7b2cbf",
        }

        def compute_min_distance(row_a, row_b):
            coords_a = {p: np.array([row_a[f'x_{p}'], row_a[f'y_{p}']], dtype=float) for p in parts}
            coords_b = {p: np.array([row_b[f'x_{p}'], row_b[f'y_{p}']], dtype=float) for p in parts}

            min_dist = np.inf
            min_pair = None

            for p1, p2 in interaction_pairs:
                dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                if dist < min_dist:
                    min_dist = dist
                    min_pair = (p1, p2)

            return min_dist, min_pair

        def first_no_contact_frame(df_a, df_b, common_frames, interaction_frame):
            for f in common_frames:
                if f <= interaction_frame:
                    continue

                row_a = df_a[df_a['frame'] == f]
                row_b = df_b[df_b['frame'] == f]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, _ = compute_min_distance(row_a.iloc[0], row_b.iloc[0])
                if min_dist > proximity_threshold:
                    return f

            return None

        def rotate_points(points, angle):
            rotation = np.array([
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)]
            ])
            return points @ rotation.T

        def first_valid_point(points):
            points = np.asarray(points, dtype=float).copy()
            valid = np.isfinite(points).all(axis=1)

            if valid.any():
                return points[np.where(valid)[0][0]]

            return None

        def register_to_origin(points, origin):
            points = np.asarray(points, dtype=float).copy()

            if origin is not None:
                points -= origin

            return points

        def temporal_colours(colour, n):
            base = np.array(plt.matplotlib.colors.to_rgb(colour))
            white = np.array([1, 1, 1], dtype=float)
            shades = []

            for i in range(n):
                fade = 0 if n == 1 else i / (n - 1)
                shade = (base * (1 - fade * 0.7)) + (white * fade * 0.7)
                shades.append(shade)

            return shades

        def plot_clean_axes(ax):
            ax.grid(False)

            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(True)
            ax.spines['bottom'].set_visible(True)

        def plot_temporal_head_path(ax, head, colour, linewidth=1.4, dot_size=9, label=None, alpha=0.9, zorder=2):
            head = np.asarray(head, dtype=float)
            valid = np.isfinite(head).all(axis=1)
            head = head[valid]

            if len(head) == 0:
                return

            dot_colours = temporal_colours(colour, len(head))

            if len(head) > 1:
                points = head.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                segment_colours = temporal_colours(colour, len(segments))
                line = LineCollection(
                    segments,
                    colors=segment_colours,
                    linewidths=linewidth,
                    alpha=alpha,
                    label=label,
                    zorder=zorder
                )
                ax.add_collection(line)

            ax.scatter(
                head[:, 0],
                head[:, 1],
                color=dot_colours,
                s=dot_size,
                alpha=alpha,
                edgecolors='none',
                zorder=zorder + 1
            )

        def transform_trajectory(rows_by_track, track_ids):
            start_rows = [
                rows_by_track[track_id].iloc[0]
                for track_id in track_ids
                if not rows_by_track[track_id].empty
            ]

            if len(start_rows) != 2:
                return None

            start_heads = np.array([
                [row['x_head'], row['y_head']]
                for row in start_rows
            ], dtype=float)
            origin = np.nanmean(start_heads, axis=0)

            early_vectors = []
            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').head(4)
                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float)
                if len(head_xy) > 1:
                    steps = head_xy[1:] - head_xy[:-1]
                    early_vectors.extend(steps[np.isfinite(steps).all(axis=1)])

            if early_vectors:
                mean_vector = np.nanmean(np.array(early_vectors), axis=0)
            else:
                mean_vector = np.array([0, 0], dtype=float)

            if np.linalg.norm(mean_vector) > 0:
                angle = (np.pi / 2) - np.arctan2(mean_vector[1], mean_vector[0])
            else:
                angle = 0

            transformed = {}

            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').copy()

                body_xy = rows[['x_body', 'y_body']].to_numpy(dtype=float) - origin
                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float) - origin

                body_xy = rotate_points(body_xy, angle)
                head_xy = rotate_points(head_xy, angle)

                transformed[track_id] = {
                    'frames': rows['frame'].to_numpy(),
                    'body': body_xy,
                    'head': head_xy,
                }

            track_0 = 0 if 0 in transformed else track_ids[0]
            track_0_head = transformed[track_0]['head']
            track_0_head = track_0_head[np.isfinite(track_0_head).all(axis=1)]

            if len(track_0_head) > 0 and track_0_head[0, 0] > 0:
                for track_id in transformed:
                    transformed[track_id]['body'][:, 0] *= -1
                    transformed[track_id]['head'][:, 0] *= -1

            all_points = []
            for track_id in track_ids:
                head_origin = first_valid_point(transformed[track_id]['head'])
                transformed[track_id]['body'] = register_to_origin(transformed[track_id]['body'], head_origin)
                transformed[track_id]['head'] = register_to_origin(transformed[track_id]['head'], head_origin)

                body_xy = transformed[track_id]['body']
                head_xy = transformed[track_id]['head']

                all_points.extend(body_xy[np.isfinite(body_xy).all(axis=1)])
                all_points.extend(head_xy[np.isfinite(head_xy).all(axis=1)])

            return transformed, all_points

        trajectories = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values('frame')

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df_a = df[df['track_id'] == track_ids[0]]
            df_b = df[df['track_id'] == track_ids[1]]

            common_frames = sorted(set(df_a['frame']).intersection(df_b['frame']))
            if not common_frames:
                continue

            interaction_number = 0
            next_allowed_frame = -np.inf

            for frame in common_frames:
                if frame < next_allowed_frame:
                    continue

                row_a = df_a[df_a['frame'] == frame]
                row_b = df_b[df_b['frame'] == frame]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, min_pair = compute_min_distance(row_a.iloc[0], row_b.iloc[0])

                if min_dist < proximity_threshold and set(min_pair) == {'head'}:
                    no_contact_frame = first_no_contact_frame(
                        df_a,
                        df_b,
                        common_frames,
                        frame
                    )

                    if no_contact_frame is None:
                        continue

                    interaction_number += 1
                    next_allowed_frame = no_contact_frame + window + 1
                    plot_frames = range(no_contact_frame, no_contact_frame + window + 1)

                    rows_by_track = {}
                    for track_id in track_ids:
                        rows = df[
                            (df['track_id'] == track_id) &
                            (df['frame'].isin(plot_frames))
                        ].copy()
                        rows_by_track[track_id] = rows

                    transformed = transform_trajectory(rows_by_track, track_ids)
                    if transformed is None:
                        continue

                    trajectory, all_points = transformed

                    trajectories.append({
                        'file': track_file,
                        'interaction_number': interaction_number,
                        'interaction_frame': frame,
                        'no_contact_frame': no_contact_frame,
                        'track_ids': track_ids,
                        'trajectory': trajectory,
                        'all_points': all_points,
                    })

        if not trajectories:
            print(f"No head-head trajectories found in {self.directory}")
            return pd.DataFrame()

        def add_empty_page(pdf, title):
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                title,
                ha="center",
                va="center",
                fontsize=9
            )
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        def mean_track_xy(items, track_id, node):
            max_len = window + 1
            xs = []
            ys = []

            for item in items:
                if track_id not in item['trajectory']:
                    continue

                xy = item['trajectory'][track_id][node]
                x = np.full(max_len, np.nan)
                y = np.full(max_len, np.nan)
                n = min(len(xy), max_len)

                if n > 0:
                    x[:n] = xy[:n, 0]
                    y[:n] = xy[:n, 1]

                xs.append(x)
                ys.append(y)

            if not xs:
                return None

            mean_xy = np.column_stack((
                np.nanmean(np.array(xs), axis=0),
                np.nanmean(np.array(ys), axis=0)
            ))
            return register_to_origin(mean_xy, first_valid_point(mean_xy))

        def set_axis_from_points(ax, plotted_points):
            plotted_points = np.array(plotted_points, dtype=float)
            plotted_points = plotted_points[np.isfinite(plotted_points).all(axis=1)]

            if len(plotted_points) == 0:
                axis_limit = 1
            else:
                axis_limit = np.nanmax(np.abs(plotted_points))
                axis_limit = max(axis_limit * 1.35, 0.25)

            ax.set_xlim(-axis_limit, axis_limit)
            ax.set_ylim(-axis_limit, axis_limit)
            ax.set_aspect('equal', adjustable='box')
            plot_clean_axes(ax)

        def write_mean_pdf(pdf_path, items, title, node):
            with PdfPages(pdf_path) as pdf:
                if not items:
                    add_empty_page(pdf, f"No {node} trajectories for {title}")
                    return

                fig, ax = plt.subplots(figsize=(4.8, 4.8))
                track_ids = sorted({
                    track_id
                    for item in items
                    for track_id in item['track_ids']
                })
                legend_handles = []
                mean_points = []

                for track_id in track_ids:
                    colour = colours.get(track_id, "#333333")
                    node_mean = mean_track_xy(items, track_id, node)

                    if node_mean is None:
                        continue

                    mean_points.extend(node_mean[np.isfinite(node_mean).all(axis=1)])

                    plot_temporal_head_path(
                        ax,
                        node_mean,
                        colour,
                        linewidth=2.5,
                        dot_size=22,
                        label=f"track {track_id} {node} mean"
                    )
                    legend_handles.append(Line2D(
                        [0],
                        [0],
                        color=colour,
                        marker='o',
                        linewidth=2.5,
                        markersize=5,
                        label=f"track {track_id} {node} mean"
                    ))

                set_axis_from_points(ax, mean_points)
                ax.set_xlabel("x, rotated and registered")
                ax.set_ylabel("y, rotated and registered")
                ax.set_title(f"{title} {node} mean trajectories\nn = {len(items)}", fontsize=9)
                ax.legend(handles=legend_handles, fontsize=7, loc="upper right", frameon=False)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        def write_mean_with_trace_pdf(pdf_path, items, title, node):
            with PdfPages(pdf_path) as pdf:
                if not items:
                    add_empty_page(pdf, f"No {node} trajectories for {title}")
                    return

                fig, ax = plt.subplots(figsize=(4.8, 4.8))
                track_ids = sorted({
                    track_id
                    for item in items
                    for track_id in item['track_ids']
                })
                legend_handles = []
                plotted_points = []

                for track_id in track_ids:
                    colour = colours.get(track_id, "#333333")

                    for item in items:
                        if track_id not in item['trajectory']:
                            continue

                        xy = np.asarray(item['trajectory'][track_id][node], dtype=float)
                        valid = np.isfinite(xy).all(axis=1)
                        xy = xy[valid]

                        if len(xy) == 0:
                            continue

                        plotted_points.extend(xy)
                        ax.plot(
                            xy[:, 0],
                            xy[:, 1],
                            color=colour,
                            linewidth=0.45,
                            alpha=0.12,
                            zorder=1
                        )

                    node_mean = mean_track_xy(items, track_id, node)

                    if node_mean is None:
                        continue

                    plotted_points.extend(node_mean[np.isfinite(node_mean).all(axis=1)])

                    plot_temporal_head_path(
                        ax,
                        node_mean,
                        colour,
                        linewidth=2.5,
                        dot_size=22,
                        label=f"track {track_id} {node} mean"
                    )
                    legend_handles.append(Line2D(
                        [0],
                        [0],
                        color=colour,
                        marker='o',
                        linewidth=2.5,
                        markersize=5,
                        label=f"track {track_id} {node} mean"
                    ))

                set_axis_from_points(ax, plotted_points)
                ax.set_xlabel("x, rotated and registered")
                ax.set_ylabel("y, rotated and registered")
                ax.set_title(f"{title} {node} mean trajectories with traces\nn = {len(items)}", fontsize=9)
                ax.legend(handles=legend_handles, fontsize=7, loc="upper right", frameon=False)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        first_contact_cutoff_frame = 1200

        def trajectory_group(item):
            if (
                item['interaction_number'] == 1
                and item['interaction_frame'] < first_contact_cutoff_frame
            ):
                return 'first'
            if item['interaction_number'] > 1:
                return 'other'
            return 'excluded_first_after_cutoff'

        first_trajectories = [item for item in trajectories if trajectory_group(item) == 'first']
        other_trajectories = [item for item in trajectories if trajectory_group(item) == 'other']

        window_prefix = f"window{window}_"
        for node in ['head', 'body']:
            first_mean_withtrace_pdf = os.path.join(output_dir, f"{window_prefix}first_mean_withtrace_{node}.pdf")
            first_mean_pdf = os.path.join(output_dir, f"{window_prefix}first_mean_{node}.pdf")
            other_mean_withtrace_pdf = os.path.join(output_dir, f"{window_prefix}other_mean_withtrace_{node}.pdf")
            other_mean_pdf = os.path.join(output_dir, f"{window_prefix}other_mean_{node}.pdf")

            write_mean_with_trace_pdf(first_mean_withtrace_pdf, first_trajectories, "first", node)
            write_mean_pdf(first_mean_pdf, first_trajectories, "first", node)
            write_mean_with_trace_pdf(other_mean_withtrace_pdf, other_trajectories, "other", node)
            write_mean_pdf(other_mean_pdf, other_trajectories, "other", node)

        summary = pd.DataFrame([
            {
                'file': item['file'],
                'interaction_number': item['interaction_number'],
                'interaction_frame': item['interaction_frame'],
                'no_contact_frame': item['no_contact_frame'],
                'trajectory_group': trajectory_group(item),
            }
            for item in trajectories
        ])

        summary.to_csv(
            os.path.join(output_dir, f"{window_prefix}trajectory_2_summary.csv"),
            index=False
        )
        return summary



    def trajectory_before(self, proximity_threshold=1, window=15):

        output_dir = os.path.join(self.directory, "trajectory_before")
        os.makedirs(output_dir, exist_ok=True)

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))
        colours = {
            0: "#1f77b4",  # nice blue for track 0
            1: "#7b2cbf",  # nice purple for track 1
        }

        def compute_min_distance(row_a, row_b):
            coords_a = {p: np.array([row_a[f'x_{p}'], row_a[f'y_{p}']], dtype=float) for p in parts}
            coords_b = {p: np.array([row_b[f'x_{p}'], row_b[f'y_{p}']], dtype=float) for p in parts}

            min_dist = np.inf
            min_pair = None

            for p1, p2 in interaction_pairs:
                dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                if dist < min_dist:
                    min_dist = dist
                    min_pair = (p1, p2)

            return min_dist, min_pair

        def first_no_contact_frame(df_a, df_b, common_frames, interaction_frame):
            for f in common_frames:
                if f <= interaction_frame:
                    continue

                row_a = df_a[df_a['frame'] == f]
                row_b = df_b[df_b['frame'] == f]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, _ = compute_min_distance(row_a.iloc[0], row_b.iloc[0])
                if min_dist > proximity_threshold:
                    return f

            return None

        def rotate_points(points, angle):
            rotation = np.array([
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)]
            ])
            return points @ rotation.T

        def temporal_colours(colour, n):
            base = np.array(plt.matplotlib.colors.to_rgb(colour))
            white = np.array([1, 1, 1], dtype=float)
            shades = []

            for i in range(n):
                if n == 1:
                    fade = 0
                else:
                    fade = i / (n - 1)

                shade = (base * (1 - fade * 0.7)) + (white * fade * 0.7)
                shades.append(shade)

            return shades

        def plot_temporal_head_path(ax, head, colour, linewidth=1.4, dot_size=9, label=None):
            head = np.asarray(head, dtype=float)
            valid = np.isfinite(head).all(axis=1)
            head = head[valid]

            if len(head) == 0:
                return

            dot_colours = temporal_colours(colour, len(head))

            if len(head) > 1:
                points = head.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                segment_colours = temporal_colours(colour, len(segments))
                line = LineCollection(
                    segments,
                    colors=segment_colours,
                    linewidths=linewidth,
                    label=label
                )
                ax.add_collection(line)

            ax.scatter(
                head[:, 0],
                head[:, 1],
                color=dot_colours,
                s=dot_size,
                alpha=0.9,
                edgecolors='none'
            )

        def transform_trajectory(rows_by_track, track_ids):
            start_rows = [
                rows_by_track[track_id].iloc[0]
                for track_id in track_ids
                if not rows_by_track[track_id].empty
            ]

            if len(start_rows) != 2:
                return None

            start_heads = np.array([
                [row['x_head'], row['y_head']]
                for row in start_rows
            ], dtype=float)
            origin = np.nanmean(start_heads, axis=0)

            early_vectors = []
            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').head(4)
                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float)
                if len(head_xy) > 1:
                    steps = head_xy[1:] - head_xy[:-1]
                    early_vectors.extend(steps[np.isfinite(steps).all(axis=1)])

            if early_vectors:
                mean_vector = np.nanmean(np.array(early_vectors), axis=0)
            else:
                mean_vector = np.array([0, 0], dtype=float)

            if np.linalg.norm(mean_vector) > 0:
                angle = (np.pi / 2) - np.arctan2(mean_vector[1], mean_vector[0])
            else:
                angle = 0

            transformed = {}

            for track_id in track_ids:
                rows = rows_by_track[track_id].sort_values('frame').copy()

                body_xy = rows[['x_body', 'y_body']].to_numpy(dtype=float) - origin
                head_xy = rows[['x_head', 'y_head']].to_numpy(dtype=float) - origin

                body_xy = rotate_points(body_xy, angle)
                head_xy = rotate_points(head_xy, angle)

                transformed[track_id] = {
                    'frames': rows['frame'].to_numpy(),
                    'body': body_xy,
                    'head': head_xy,
                }

            track_0 = 0 if 0 in transformed else track_ids[0]
            track_0_head = transformed[track_0]['head']
            track_0_head = track_0_head[np.isfinite(track_0_head).all(axis=1)]

            if len(track_0_head) > 0 and track_0_head[0, 0] > 0:
                for track_id in transformed:
                    transformed[track_id]['body'][:, 0] *= -1
                    transformed[track_id]['head'][:, 0] *= -1

            all_points = []
            for track_id in track_ids:
                body_xy = transformed[track_id]['body']
                head_xy = transformed[track_id]['head']

                all_points.extend(body_xy[np.isfinite(body_xy).all(axis=1)])
                all_points.extend(head_xy[np.isfinite(head_xy).all(axis=1)])

            return transformed, all_points

        trajectories = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values('frame')

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df_a = df[df['track_id'] == track_ids[0]]
            df_b = df[df['track_id'] == track_ids[1]]

            common_frames = sorted(set(df_a['frame']).intersection(df_b['frame']))
            if not common_frames:
                continue

            interaction_number = 0
            next_allowed_frame = -np.inf

            for frame in common_frames:
                if frame < next_allowed_frame:
                    continue

                row_a = df_a[df_a['frame'] == frame]
                row_b = df_b[df_b['frame'] == frame]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, min_pair = compute_min_distance(row_a.iloc[0], row_b.iloc[0])

                if min_dist < proximity_threshold and set(min_pair) == {'head'}:
                    no_contact_frame = first_no_contact_frame(
                        df_a,
                        df_b,
                        common_frames,
                        frame
                    )

                    if no_contact_frame is None:
                        continue

                    interaction_number += 1
                    next_allowed_frame = no_contact_frame + 1
                    plot_frames = range(frame - window, frame + 1)

                    rows_by_track = {}
                    for track_id in track_ids:
                        rows = df[
                            (df['track_id'] == track_id) &
                            (df['frame'].isin(plot_frames))
                        ].copy()
                        rows_by_track[track_id] = rows

                    transformed = transform_trajectory(rows_by_track, track_ids)
                    if transformed is None:
                        continue

                    trajectory, all_points = transformed

                    trajectories.append({
                        'file': track_file,
                        'interaction_number': interaction_number,
                        'interaction_frame': frame,
                        'no_contact_frame': no_contact_frame,
                        'track_ids': track_ids,
                        'trajectory': trajectory,
                        'all_points': all_points,
                    })

        if not trajectories:
            print(f"No head-head trajectories before contact found in {self.directory}")
            return pd.DataFrame()

        all_points = []
        for item in trajectories:
            all_points.extend(item['all_points'])

        all_points = np.array(all_points, dtype=float)
        all_points = all_points[np.isfinite(all_points).all(axis=1)]

        if len(all_points) == 0:
            axis_limit = 1
        else:
            axis_limit = np.nanmax(np.abs(all_points))
            axis_limit = max(axis_limit * 1.15, 1)

        def plot_one_axis(ax, item, show_labels=False):
            for track_id in item['track_ids']:
                colour = colours.get(track_id, "#333333")
                trajectory = item['trajectory'][track_id]
                head = trajectory['head']

                plot_temporal_head_path(ax, head, colour)

            ax.axhline(0, color="#dddddd", linewidth=0.8)
            ax.axvline(0, color="#dddddd", linewidth=0.8)
            ax.set_xlim(-axis_limit, axis_limit)
            ax.set_ylim(-axis_limit, axis_limit)
            ax.set_aspect('equal', adjustable='box')
            ax.grid(True, color="#eeeeee", linewidth=0.6)
            if show_labels:
                ax.set_xlabel("x")
                ax.set_ylabel("y")
            else:
                ax.set_xticklabels([])
                ax.set_yticklabels([])
            ax.set_title(
                f"{item['file']}\n"
                f"int {item['interaction_number']} | "
                f"c {item['interaction_frame']} | "
                f"nc {item['no_contact_frame']}",
                fontsize=5
            )

        def add_empty_page(pdf, title):
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                title,
                ha="center",
                va="center",
                fontsize=9
            )
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        def write_grid_pdf(pdf_path, items, empty_title, plots_per_page=25):
            with PdfPages(pdf_path) as pdf:
                if not items:
                    add_empty_page(pdf, empty_title)
                    return

                for start in range(0, len(items), plots_per_page):
                    page_items = items[start:start + plots_per_page]
                    fig, axes = plt.subplots(5, 5, figsize=(11, 11))
                    axes = axes.flatten()

                    for ax, item in zip(axes, page_items):
                        plot_one_axis(ax, item)

                    for ax in axes[len(page_items):]:
                        ax.axis("off")

                    fig.tight_layout()
                    pdf.savefig(fig)
                    plt.close(fig)

        def mean_track_xy(items, track_id, node):
            max_len = window + 1
            xs = []
            ys = []

            for item in items:
                if track_id not in item['trajectory']:
                    continue

                xy = item['trajectory'][track_id][node]
                x = np.full(max_len, np.nan)
                y = np.full(max_len, np.nan)
                n = min(len(xy), max_len)

                if n > 0:
                    x[:n] = xy[:n, 0]
                    y[:n] = xy[:n, 1]

                xs.append(x)
                ys.append(y)

            if not xs:
                return None

            return np.column_stack((
                np.nanmean(np.array(xs), axis=0),
                np.nanmean(np.array(ys), axis=0)
            ))

        def write_mean_pdf(pdf_path, items, title):
            with PdfPages(pdf_path) as pdf:
                if not items:
                    add_empty_page(pdf, f"No trajectories for {title}")
                    return

                fig, ax = plt.subplots(figsize=(4.8, 4.8))
                track_ids = sorted({
                    track_id
                    for item in items
                    for track_id in item['track_ids']
                })
                legend_handles = []
                mean_points = []

                for track_id in track_ids:
                    colour = colours.get(track_id, "#333333")
                    head_mean = mean_track_xy(items, track_id, 'head')

                    if head_mean is None:
                        continue

                    mean_points.extend(head_mean[np.isfinite(head_mean).all(axis=1)])

                    plot_temporal_head_path(
                        ax,
                        head_mean,
                        colour,
                        linewidth=2.5,
                        dot_size=22,
                        label=f"track {track_id} head mean"
                    )
                    legend_handles.append(Line2D(
                        [0],
                        [0],
                        color=colour,
                        marker='o',
                        linewidth=2.5,
                        markersize=5,
                        label=f"track {track_id} head mean"
                    ))

                ax.axhline(0, color="#dddddd", linewidth=0.8)
                ax.axvline(0, color="#dddddd", linewidth=0.8)
                mean_points = np.array(mean_points, dtype=float)
                if len(mean_points) == 0:
                    mean_axis_limit = 1
                else:
                    mean_axis_limit = np.nanmax(np.abs(mean_points))
                    mean_axis_limit = max(mean_axis_limit * 1.35, 0.25)

                ax.set_xlim(-mean_axis_limit, mean_axis_limit)
                ax.set_ylim(-mean_axis_limit, mean_axis_limit)
                ax.set_aspect('equal', adjustable='box')
                ax.grid(True, color="#eeeeee", linewidth=0.6)
                ax.set_xlabel("x, rotated and centred")
                ax.set_ylabel("y, rotated and centred")
                ax.set_title(f"{title} mean trajectories\nn = {len(items)}", fontsize=9)
                ax.legend(handles=legend_handles, fontsize=7, loc="upper right", frameon=False)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        window_prefix = f"window{window}_"
        first_pdf_name = f"{window_prefix}first.pdf"
        other_pdf_name = f"{window_prefix}other.pdf"

        first_pdf = os.path.join(output_dir, first_pdf_name)
        other_pdf = os.path.join(output_dir, other_pdf_name)
        first_mean_pdf = os.path.join(output_dir, f"{window_prefix}first_mean.pdf")
        other_mean_pdf = os.path.join(output_dir, f"{window_prefix}other_mean.pdf")
        all_mean_pdf = os.path.join(output_dir, f"{window_prefix}all_mean.pdf")

        first_contact_cutoff_frame = 1200

        def trajectory_group(item):
            if (
                item['interaction_number'] == 1
                and item['interaction_frame'] < first_contact_cutoff_frame
            ):
                return 'first'
            if item['interaction_number'] > 1:
                return 'other'
            return 'excluded_first_after_cutoff'

        first_trajectories = [item for item in trajectories if trajectory_group(item) == 'first']
        other_trajectories = [item for item in trajectories if trajectory_group(item) == 'other']

        write_grid_pdf(first_pdf, first_trajectories, "No first head-head trajectories before contact found")
        write_grid_pdf(other_pdf, other_trajectories, "No later head-head trajectories before contact found")
        write_mean_pdf(first_mean_pdf, first_trajectories, "first")
        write_mean_pdf(other_mean_pdf, other_trajectories, "other")
        write_mean_pdf(all_mean_pdf, trajectories, "all")

        summary = pd.DataFrame([
            {
                'file': item['file'],
                'interaction_number': item['interaction_number'],
                'interaction_frame': item['interaction_frame'],
                'no_contact_frame': item['no_contact_frame'],
                'trajectory_group': trajectory_group(item),
                'pdf': (
                    first_pdf_name if trajectory_group(item) == 'first'
                    else other_pdf_name if trajectory_group(item) == 'other'
                    else ''
                ),
            }
            for item in trajectories
        ])

        summary.to_csv(
            os.path.join(output_dir, f"{window_prefix}trajectory_summary.csv"),
            index=False
        )
        return summary

    
    # METHOD MOVEMENT_DIRECTION: CALCULATES THE DIRECTION OF MOVEMENT BASED ON BODY NODES OVER TIME 
    def movement_direction(self):

        def angle_calculator(vector_A, vector_B):

            # convert to an array for mathmatical ease 
            A = np.array(vector_A, dtype=np.float64)
            B = np.array(vector_B, dtype=np.float64)
            
            # Ensure there are no NaN values in the vectors and check for zero-length vectors
            if not np.isnan(A).any() and not np.isnan(B).any():
                # calculate magnitude of the vector
                magnitude_A = np.linalg.norm(A)
                magnitude_B = np.linalg.norm(B)
                
                # ensure magnitude =! 0
                if magnitude_A != 0 and magnitude_B != 0:
                    # Calculate the dot product
                    dot_product = np.dot(A, B)
                    
                    # cosθ
                    cos_theta = dot_product / (magnitude_A * magnitude_B)
                    cos_theta = np.clip(cos_theta, -1.0, 1.0)  # Ensure valid range for arccos
        
                    # θ in radians
                    theta_radians = np.arccos(cos_theta)
                    # θ in degrees
                    theta_degrees = np.degrees(theta_radians)
                    return theta_degrees
            
            return np.nan
        
        data = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]
            df = df.sort_values(['track_id', 'frame'])

            for track_id, group in df.groupby('track_id'):
                group = group.sort_values(by='frame')

                body_positions = group[['x_body', 'y_body']].to_numpy(dtype=float)

                vectors = body_positions[1:] - body_positions[:-1] # foo[:-1] (slice) give me everything up to, but not including, the last item
                # makes two lists which are then subtracted to give vector between consecutive frames

                angles = [angle_calculator(vectors[i], vectors[i+1]) for i in range(len(vectors)-1)]

                # angle_frames = group['frame'].to_numpy()[2:]
                angle_frames = group['frame'].to_numpy()[1:-1]


                data.append(pd.DataFrame({
                    'file': track_file,
                    'track_id': track_id,
                    'frame': angle_frames,
                    'movement_angle': angles
                }))
        
        angle_df = pd.concat(data, ignore_index=True)
        angle_df.to_csv(os.path.join(self.directory, "movement_direction.csv"), index=False)
        return angle_df
    


    # METHOD COMPUTE_DIGGING: THIS METHOD DETECTS IF LARVAE ARE DIGGING (IN ABSENCE OF MAN-MADE HOLE)

    def compute_digging(self, df):
        df = df.sort_values(['track_id', 'frame']).reset_index(drop=True)

        def close_short_gaps(mask, max_gap=20):
            mask = np.asarray(mask, dtype=bool).copy()
            i = 0
            while i < len(mask):
                if mask[i]:
                    i += 1
                    continue

                start = i
                while i < len(mask) and not mask[i]:
                    i += 1

                if start > 0 and i < len(mask) and (i - start) <= max_gap:
                    mask[start:i] = True

            return mask

        # Smooth body position before calculating local confinement.
        df['x'] = (
            df.groupby('track_id')['x_body']
            .transform(lambda x: x.rolling(window=5, min_periods=1, center=True).median())
        )
        df['y'] = (
            df.groupby('track_id')['y_body']
            .transform(lambda y: y.rolling(window=5, min_periods=1, center=True).median())
        )

        # Differences and frame-to-frame speed.
        df['dx'] = df.groupby('track_id')['x'].diff().fillna(0)
        df['dy'] = df.groupby('track_id')['y'].diff().fillna(0)
        df['distance'] = np.sqrt(df['dx']**2 + df['dy']**2)
        df['is_moving'] = df['distance'] > 0.1

        grouped = df.groupby('track_id')
        for window in (20, 30, 60):
            df[f'path_{window}'] = (
                grouped['distance']
                .transform(lambda x: x.rolling(window=window, min_periods=1).sum())
            )
            df[f'displacement_{window}'] = np.sqrt(
                (df['x'] - grouped['x'].shift(window))**2
                + (df['y'] - grouped['y'].shift(window))**2
            )
            x_std = grouped['x'].transform(lambda x: x.rolling(window=window, min_periods=1).std())
            y_std = grouped['y'].transform(lambda y: y.rolling(window=window, min_periods=1).std())
            df[f'position_std_{window}'] = np.sqrt(x_std**2 + y_std**2)

        df['pose_length'] = (
            np.sqrt((df['x_head'] - df['x_body'])**2 + (df['y_head'] - df['y_body'])**2)
            + np.sqrt((df['x_body'] - df['x_tail'])**2 + (df['y_body'] - df['y_tail'])**2)
        )
        df['pose_length_smooth'] = (
            grouped['pose_length']
            .transform(lambda x: x.rolling(window=20, min_periods=1, center=True).median())
        )

        df['confined_movement'] = (
            (
                (df['path_20'] <= 24)
                & (df['displacement_20'] <= 20)
                & (df['position_std_20'] <= 7)
            )
            | (
                (df['path_30'] <= 35)
                & (df['displacement_30'] <= 26)
                & (df['position_std_30'] <= 9)
            )
            | (
                (df['path_60'] <= 55)
                & (df['displacement_60'] <= 30)
                & (df['position_std_60'] <= 12)
            )
        ).fillna(False)
        df['compact_posture'] = (df['pose_length_smooth'] <= 38).fillna(False)
        df['digging_status'] = False

        min_run = 280 # 300 for agarose # trying 280 for food - plates
        max_gap = 20
        backfill = 20
        min_after_compact = 120

        for track_id, group in df.groupby('track_id'):
            idx = group.index.to_numpy()
            confined = close_short_gaps(group['confined_movement'].to_numpy(), max_gap=max_gap)
            compact = group['compact_posture'].to_numpy()
            track_digging = np.zeros(len(group), dtype=bool)

            i = 0
            while i < len(group):
                if not confined[i]:
                    i += 1
                    continue

                start = i
                while i < len(group) and confined[i]:
                    i += 1
                end = i

                if (end - start) < min_run:
                    continue

                compact_idx = np.where(compact[start:end])[0]
                if len(compact_idx) == 0:
                    continue

                onset = start + compact_idx[0]
                if (end - onset) < min_after_compact:
                    continue

                onset = max(0, onset - backfill)
                track_digging[onset:end] = True

            df.loc[idx, 'digging_status'] = track_digging

        # df.to_csv(os.path.join(self.directory, 'test.csv'), index=False)

        return df


    # METHOD TOTAL_DIGGING: THIS METHOD DETECTS HOW MANY LARVAE ARE DIGGING 

    def total_digging(self, total_larvae=None, cleaned=False):

        digging_behaviour = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]
            df = self.compute_digging(df)  # apply dynamic method

            digging_behaviour.append({
                'file': track_file,
                'digging_behaviour': 'Y' if df['digging_status'].any() else 'N'
            })

        result = pd.DataFrame(digging_behaviour)
        filename = "digging_behaviour.csv"

        result.to_csv(os.path.join(self.directory, filename), index=False)
        return result
    

    ### METHOD DIGGING_BEHAVIOUR:

    def digging_behaviour(self):

        single_larvae = []
        two_larvae = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]
            df = self.compute_digging(df)

            for frame, group in df.groupby('frame'):
                digging = group[group['digging_status']]
                not_digging = group[~group['digging_status']]

                # Exactly 1 digger: distance to all others
                if len(digging) == 1 and not not_digging.empty:

                    digger_coords = digging[['x_body', 'y_body']].values
                    others_coords = not_digging[['x_body', 'y_body']].values
                    distances = cdist(digger_coords, others_coords)[0]

                    for target_id, dist in zip(not_digging['track_id'], distances):
                        single_larvae.append({
                            'frame': frame,
                            'file': track_file,
                            'digger_id': digging['track_id'].values[0],
                            'target_id': target_id,
                            'distance': dist
                        })
                # Exactly 2 diggers: mutual distance
                elif len(digging) == 2:
                    coords = digging[['x_body', 'y_body']].values
                    dist = np.linalg.norm(coords[0] - coords[1])
                    ids = digging['track_id'].values
                    two_larvae.append({
                        'frame': frame,
                        'file': track_file,
                        'digger_id_1': ids[0],
                        'digger_id_2': ids[1],
                        'distance': dist
                    })

        df_single = pd.DataFrame(single_larvae)    
        df_two = pd.DataFrame(two_larvae)

        df_single.to_csv(os.path.join(self.directory, 'digging_distances_single.csv'), index=False)
        df_two.to_csv(os.path.join(self.directory, 'digging_distances_pair.csv'), index=False)

    


    ### METHOD INTERACTION_TYPES_CLOSEST: COUNTS CLOSEST! PROXIMAL CONTACTS BETWEEN LARVAE (1MM THRESHOLD) 
    def interaction_types_closest(self, threshold=1):

        """
        Frame-level closest-contact detection (no bouts).
        For each larval pair per frame:
        - compute all 9 node-node distances
        - keep only the minimum distance + its node-node type
        - only log frames where min distance < threshold
        Output: one row per (file, frame, pair) contact frame
        """

        data = []
        no_contacts = []

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))

        def unify_interaction_type(part1, part2):
            return '_'.join(sorted([part1, part2]))

        def process_track_pair(track_a, track_b, df, track_file):
            results = []
            track_a_data = df[df['track_id'] == track_a]
            track_b_data = df[df['track_id'] == track_b]

            common_frames = sorted(set(track_a_data['frame']).intersection(track_b_data['frame']))
            if not common_frames:
                return results

            for frame in common_frames:
                row_a = track_a_data[track_a_data['frame'] == frame]
                row_b = track_b_data[track_b_data['frame'] == frame]
                if row_a.empty or row_b.empty:
                    continue

                # build coords
                coords_a = {p: row_a[[f'x_{p}', f'y_{p}']].to_numpy().flatten() for p in parts}
                coords_b = {p: row_b[[f'x_{p}', f'y_{p}']].to_numpy().flatten() for p in parts}

                # compute all 9 distances, keep minimum
                min_dist = float('inf')
            #   min_type = None
                min_part_a = None
                min_part_b = None
                for part1, part2 in interaction_pairs:
                    dist = np.linalg.norm(coords_a[part1] - coords_b[part2])
                    if dist < min_dist:
                        min_dist = dist
                        min_part_a = part1
                        min_part_b = part2
                        # min_type = unify_interaction_type(part1, part2)

                if min_dist < threshold:
                    results.append({
                        'file': track_file,
                        'frame': frame,
                        'Interaction Pair': tuple(sorted((track_a, track_b))),
                        'track_0': track_a,
                        'track_1': track_b,
                        'track_0_node': min_part_a,
                        'track_1_node': min_part_b,
                        'Distance': min_dist,
                        'Closest Interaction Type': unify_interaction_type(min_part_a, min_part_b)
                    })

            return results

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values(by='frame')

            track_ids = sorted(df['track_id'].unique()) # 0 always first
            track_combinations = list(combinations(track_ids, 2))

            all_results = Parallel(n_jobs=-1)(
                delayed(process_track_pair)(track_a, track_b, df, track_file)
                for track_a, track_b in track_combinations
            )

            flattened_results = [item for sublist in all_results for item in sublist]
            if not flattened_results:
                print(f"No closest-contact frames for {track_file}")
                no_contacts.append(track_file)
                continue

            data.append(pd.DataFrame(flattened_results))

        # placeholders for files with none
        for file in no_contacts:
            data.append(pd.DataFrame([{
                'file': file,
                'frame': np.nan,
                'Interaction Pair': None,
                'Distance': np.nan,
                'Closest Interaction Type': None
            }]))

        closest_df = pd.concat(data, ignore_index=True)

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"closest_contacts_{threshold}mm{suffix}.csv"
        closest_df.to_csv(os.path.join(self.directory, filename), index=False)

        return closest_df


    # METHOD FOOD_PLATES_INTERACTIONS: INTERACTION ANALYSIS WITH DIGGING CONTEXT KEPT

    def food_plates_interactions(self, threshold=1.0, continue_threshold=1.5):

        """
        Food plates need the digging rows kept, not masked out.
        This method:
        - detects digging before mm conversion
        - marks whether each larva has already dug by each frame
        - detects frame-level contacts
        - detects bouts using the same start/continue logic as interaction_type_bout
        """

        body_parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(body_parts, body_parts))

        unified_types = [
            'head_head', 'tail_tail', 'body_body',
            'body_head', 'body_tail', 'head_tail'
        ]

        contact_columns = [
            'file', 'frame', 'Interaction Pair',
            'track_1', 'track_2', 'track_1_node', 'track_2_node',
            'Distance', 'Closest Interaction Type',
            'track_1_digging_status', 'track_2_digging_status',
            'track_1_has_dug', 'track_2_has_dug',
            'active_digging_count', 'active_digging_context',
            'dug_count', 'dug_context'
        ]

        bout_columns = [
            'file', 'bout_id', 'track_1', 'track_2',
            'start_frame', 'end_frame', 'duration',
            'initial_type', 'predominant_type',
            'start_track_1_digging_status', 'start_track_2_digging_status',
            'start_track_1_has_dug', 'start_track_2_has_dug',
            'start_active_digging_context', 'start_dug_context',
            'end_track_1_digging_status', 'end_track_2_digging_status',
            'end_track_1_has_dug', 'end_track_2_has_dug',
            'end_active_digging_context', 'end_dug_context',
            'track_1_digging_frames', 'track_2_digging_frames',
            'either_digging_frames', 'both_digging_frames',
            'track_1_dug_during_bout', 'track_2_dug_during_bout',
            'dug_count_during_bout', 'dug_context_during_bout',
            'any_digging_during_bout', 'both_digging_same_frame_during_bout',
        ] + unified_types

        def unify_interaction_type(part1, part2):
            return '_'.join(sorted([part1, part2]))

        def digging_context(count):
            if count == 0:
                return 'neither_dug'
            if count == 1:
                return 'one_dug'
            return 'both_dug'

        def get_conversion_factor(match):
            perimeter_polygon = match.get('perimeter_polygon')

            if perimeter_polygon:
                minx, miny, maxx, maxy = perimeter_polygon.bounds
                diameter = maxx - minx
                conversion_factor = 90 / diameter

                threshold = 0.09
                if conversion_factor > threshold:
                    print(f"WARNING: DEFAULT CONVERSION FACTOR (90/1032) USED for {match['track_file']} - perimeter gives {conversion_factor:.3f}, which is above the threshold {threshold}")
                    conversion_factor = 90 / 1032
            else:
                print(f"WARNING: DEFAULT CONVERSION FACTOR (90/1032) USED for {match['track_file']} - no perimeter detected")
                conversion_factor = 90 / 1032

            return conversion_factor

        def prepare_food_plate_df(df, conversion_factor):
            df = self.compute_digging(df.copy())
            df = df.sort_values(['track_id', 'frame']).reset_index(drop=True)
            df['has_dug'] = df.groupby('track_id')['digging_status'].cummax()

            pixel_columns = ['x_tail', 'y_tail', 'x_body', 'y_body', 'x_head', 'y_head']
            df[pixel_columns] = df[pixel_columns] * conversion_factor

            return df

        def pair_digging_summary(frame_data, pair):
            row_1 = frame_data[frame_data['track_id'] == pair[0]]
            row_2 = frame_data[frame_data['track_id'] == pair[1]]

            if row_1.empty or row_2.empty:
                return None

            row_1 = row_1.iloc[0]
            row_2 = row_2.iloc[0]

            track_1_digging = bool(row_1['digging_status'])
            track_2_digging = bool(row_2['digging_status'])
            track_1_has_dug = bool(row_1['has_dug'])
            track_2_has_dug = bool(row_2['has_dug'])

            active_count = int(track_1_digging) + int(track_2_digging)
            dug_count = int(track_1_has_dug) + int(track_2_has_dug)

            return {
                'track_1_digging_status': track_1_digging,
                'track_2_digging_status': track_2_digging,
                'track_1_has_dug': track_1_has_dug,
                'track_2_has_dug': track_2_has_dug,
                'active_digging_count': active_count,
                'active_digging_context': digging_context(active_count),
                'dug_count': dug_count,
                'dug_context': digging_context(dug_count)
            }

        def add_digging_to_bout(bout, summary):
            bout['end_digging'] = summary.copy()
            bout['track_1_digging_frames'] += int(summary['track_1_digging_status'])
            bout['track_2_digging_frames'] += int(summary['track_2_digging_status'])
            bout['either_digging_frames'] += int(summary['active_digging_count'] > 0)
            bout['both_digging_frames'] += int(summary['active_digging_count'] == 2)

        def finalize_bout(track_file, pair, bout, bouts):
            interactions_all = bout['interactions']
            if not interactions_all:
                return

            type_counts = Counter(interactions_all)
            start = bout['start_digging']
            end = bout['end_digging']
            track_1_dug_during_bout = bout['track_1_digging_frames'] > 0
            track_2_dug_during_bout = bout['track_2_digging_frames'] > 0
            dug_count_during_bout = (
                int(track_1_dug_during_bout)
                + int(track_2_dug_during_bout)
            )

            bout_data = {
                'file': track_file,
                'bout_id': bout['bout_id'],
                'track_1': pair[0],
                'track_2': pair[1],
                'start_frame': bout['start_frame'],
                'end_frame': bout['end_frame'],
                'duration': bout['end_frame'] - bout['start_frame'] + 1,
                'initial_type': interactions_all[0],
                'predominant_type': Counter(interactions_all).most_common(1)[0][0],
                'start_track_1_digging_status': start['track_1_digging_status'],
                'start_track_2_digging_status': start['track_2_digging_status'],
                'start_track_1_has_dug': start['track_1_has_dug'],
                'start_track_2_has_dug': start['track_2_has_dug'],
                'start_active_digging_context': start['active_digging_context'],
                'start_dug_context': start['dug_context'],
                'end_track_1_digging_status': end['track_1_digging_status'],
                'end_track_2_digging_status': end['track_2_digging_status'],
                'end_track_1_has_dug': end['track_1_has_dug'],
                'end_track_2_has_dug': end['track_2_has_dug'],
                'end_active_digging_context': end['active_digging_context'],
                'end_dug_context': end['dug_context'],
                'track_1_digging_frames': bout['track_1_digging_frames'],
                'track_2_digging_frames': bout['track_2_digging_frames'],
                'either_digging_frames': bout['either_digging_frames'],
                'both_digging_frames': bout['both_digging_frames'],
                'track_1_dug_during_bout': track_1_dug_during_bout,
                'track_2_dug_during_bout': track_2_dug_during_bout,
                'dug_count_during_bout': dug_count_during_bout,
                'dug_context_during_bout': digging_context(dug_count_during_bout),
                'any_digging_during_bout': bout['either_digging_frames'] > 0,
                'both_digging_same_frame_during_bout': bout['both_digging_frames'] > 0,
            }

            for t in unified_types:
                bout_data[t] = type_counts.get(t, 0)

            bouts.append(bout_data)

        contact_rows = []
        bouts = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            conversion_factor = get_conversion_factor(match)
            df = prepare_food_plate_df(self.track_data[track_file], conversion_factor)
            df.sort_values(by='frame', inplace=True)

            active_bouts = {}
            bout_counter = 0
            file_contact_count = 0

            for frame in df['frame'].unique():
                frame_data = df[df['frame'] == frame]
                track_ids = sorted(frame_data['track_id'].unique())

                coords = {
                    part: {
                        row['track_id']: np.array([row[f'x_{part}'], row[f'y_{part}']])
                        for _, row in frame_data.iterrows()
                    }
                    for part in body_parts
                }

                interacting_pairs = {}
                close_pairs = {}

                for id1, id2 in itertools.combinations(track_ids, 2):

                    interactions = []
                    min_dist = float('inf')
                    closest_type = None
                    closest_part_1 = None
                    closest_part_2 = None

                    for part1, part2 in interaction_pairs:
                        coord1 = coords[part1].get(id1)
                        coord2 = coords[part2].get(id2)
                        if coord1 is None or coord2 is None:
                            continue

                        dist = np.linalg.norm(coord1 - coord2)

                        if dist < min_dist:
                            min_dist = dist
                            closest_type = unify_interaction_type(part1, part2)
                            closest_part_1 = part1
                            closest_part_2 = part2

                        if dist < threshold:
                            interactions.append(unify_interaction_type(part1, part2))

                    pair_key = tuple(sorted((id1, id2)))

                    summary = pair_digging_summary(frame_data, pair_key)
                    # Active digging itself should not be counted as interaction.
                    # The has_dug columns are still kept for later non-digging contacts.
                    if summary is None or summary['active_digging_count'] > 0:
                        continue

                    if closest_type is not None and min_dist < continue_threshold:
                        close_pairs[pair_key] = closest_type

                    if interactions:
                        interacting_pairs[pair_key] = interactions
                        summary = pair_digging_summary(frame_data, pair_key)

                        if summary is not None:
                            contact_rows.append({
                                'file': track_file,
                                'frame': frame,
                                'Interaction Pair': pair_key,
                                'track_1': pair_key[0],
                                'track_2': pair_key[1],
                                'track_1_node': closest_part_1,
                                'track_2_node': closest_part_2,
                                'Distance': min_dist,
                                'Closest Interaction Type': closest_type,
                                **summary
                            })
                            file_contact_count += 1

                current_close = set(close_pairs.keys())

                for pair in list(active_bouts.keys()):
                    if pair not in current_close:
                        bout = active_bouts.pop(pair)
                        finalize_bout(track_file, pair, bout, bouts)

                for pair in list(active_bouts.keys()):
                    summary = pair_digging_summary(frame_data, pair)
                    if summary is None:
                        continue

                    active_bouts[pair]['end_frame'] = frame
                    add_digging_to_bout(active_bouts[pair], summary)

                    if pair in interacting_pairs:
                        active_bouts[pair]['interactions'].extend(interacting_pairs[pair])
                    else:
                        active_bouts[pair]['interactions'].append(close_pairs[pair])

                for pair, interactions in interacting_pairs.items():
                    if pair in active_bouts:
                        continue

                    summary = pair_digging_summary(frame_data, pair)
                    if summary is None:
                        continue

                    active_bouts[pair] = {
                        'bout_id': bout_counter,
                        'start_frame': frame,
                        'end_frame': frame,
                        'interactions': interactions.copy(),
                        'start_digging': summary.copy(),
                        'end_digging': summary.copy(),
                        'track_1_digging_frames': 0,
                        'track_2_digging_frames': 0,
                        'either_digging_frames': 0,
                        'both_digging_frames': 0,
                    }
                    add_digging_to_bout(active_bouts[pair], summary)
                    bout_counter += 1

            for pair, bout in active_bouts.items():
                finalize_bout(track_file, pair, bout, bouts)

            if file_contact_count == 0:
                contact_rows.append({
                    'file': track_file,
                    'frame': np.nan,
                    'Interaction Pair': None,
                    'Distance': np.nan,
                    'Closest Interaction Type': None,
                })
                print(f"No food-plate contact frames for {track_file}")

        contact_df = pd.DataFrame(contact_rows)
        for column in contact_columns:
            if column not in contact_df.columns:
                contact_df[column] = np.nan
        contact_df = contact_df[contact_columns]

        bout_df = pd.DataFrame(bouts)
        for column in bout_columns:
            if column not in bout_df.columns:
                bout_df[column] = np.nan
        bout_df = bout_df[bout_columns]

        if not bout_df.empty:
            bout_df = bout_df.sort_values(by=['file', 'bout_id'])

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        contact_filename = f"food_plate_interaction_frames.csv"
        bout_filename = f"food_plate_interaction_bouts.csv"

        contact_df.to_csv(os.path.join(self.directory, contact_filename), index=False)
        bout_df.to_csv(os.path.join(self.directory, bout_filename), index=False)

        return contact_df, bout_df


    # METHOD INTERACTION_BOUT_DYNAMICS: 

    def interaction_bout_dynamics(self): ### method above must be run already 

        bout_df = pd.read_csv(os.path.join(self.directory, "interaction_type_bout.csv"))

        # Melt into long form: one row per larva per bout
        larva_rows = []
        for _, row in bout_df.iterrows():
            for role in ['track_1', 'track_2']:
                larva_id = row[role]
                partner_id = row['track_2'] if role == 'track_1' else row['track_1'] # want both prospectives 
                larva_rows.append({
                    'file': row['file'],
                    'larva_id': larva_id,
                    'partner_id': partner_id,
                    'start_frame': row['start_frame'],
                    'end_frame': row['end_frame'],
                    'duration': row['duration'],
                    'initial_type': row['initial_type'],
                    'predominant_type': row['predominant_type']
                    # 'original_bout_id': row['bout_id']
                })

        df = pd.DataFrame(larva_rows)
        df.sort_values(by=['file', 'larva_id', 'start_frame'], inplace=True)

        df['bout_number'] = df.groupby(['file', 'larva_id']).cumcount() + 1 #bout id per larva 
        df['time_since_last_bout'] = df.groupby(['file', 'larva_id'])['start_frame'].diff().fillna(pd.NA) # time since last bout

        # Previous partner
        df['prev_partner'] = df.groupby(['file', 'larva_id'])['partner_id'].shift()
        df['same_partner'] = df['partner_id'] == df['prev_partner']
        # df['same_partner'] = df['same_partner'].map({True: 'yes', False: 'no', pd.NA: pd.NA})

        # Save bout-level breakdown (optional, comment out if not wanted)
        out_file = os.path.join(self.directory, "inter_bout_dynamics.csv")
        df.to_csv(out_file, index=False)



    def nearest_neighbour(self):

        dfs = []

        parts = ['head', 'body', 'tail']

        def unify_interaction_type(p1, p2):
            return '-'.join(sorted([p1, p2]))

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            df = df.sort_values(by='frame', ascending=True)
            df['filename'] = track_file

            # --------------------------------------------------
            # SPEED + ACCELERATION
            # --------------------------------------------------
            def speed(group, x, y):
                dx = group[x].diff()
                dy = group[y].diff()
                dist = np.sqrt(dx**2 + dy**2)
                dt = group['frame'].diff()
                return dist / dt.replace(0, np.nan)

            df['speed'] = (
                df.groupby('track_id')
                .apply(lambda g: speed(g, 'x_body', 'y_body'))
                .reset_index(level=0, drop=True)
            )

            df['acceleration'] = (
                df.groupby('track_id')['speed'].diff()
                / df.groupby('track_id')['frame'].diff()
            )

            # --------------------------------------------------
            # BODY ANGLE (UNCHANGED)
            # --------------------------------------------------
            df['v1_x'] = df['x_head'] - df['x_body']
            df['v1_y'] = df['y_head'] - df['y_body']
            df['v2_x'] = df['x_tail'] - df['x_body']
            df['v2_y'] = df['y_tail'] - df['y_body']

            def calculate_angle(df, v1_x, v1_y, v2_x, v2_y):
                dot = df[v1_x] * df[v2_x] + df[v1_y] * df[v2_y]
                mag1 = np.hypot(df[v1_x], df[v1_y])
                mag2 = np.hypot(df[v2_x], df[v2_y])
                cos = np.clip(dot / (mag1 * mag2), -1, 1)
                return np.degrees(np.arccos(cos))

            df['angle'] = calculate_angle(df, 'v1_x', 'v1_y', 'v2_x', 'v2_y')

            # --------------------------------------------------
            # OUTPUT COLUMNS
            # --------------------------------------------------
            df['body-body'] = np.nan

            df['other_id'] = np.nan
            df['closest_node_interaction'] = np.nan
            df['closest_node_distance'] = np.nan
            df['approach_angle'] = np.nan

            df['head_other_id'] = np.nan
            df['closest_node_to_head'] = np.nan
            df['head_distance'] = np.nan

            # --------------------------------------------------
            # PER-FRAME COMPUTATION
            # --------------------------------------------------
            for frame, frame_df in df.groupby('frame'):
                if frame_df['track_id'].nunique() < 2:
                    continue

                # ==========================
                # BODY–BODY NEAREST
                # ==========================
                body_coords = frame_df[['x_body', 'y_body']].to_numpy(float)
                D_body = cdist(body_coords, body_coords)
                np.fill_diagonal(D_body, np.nan)

                df.loc[
                    frame_df.index,
                    'body-body'
                ] = np.nanmin(D_body, axis=1)

                # ==========================
                # NODE–NODE NEAREST
                # ==========================
                node_rows = []
                for idx, row in frame_df.iterrows():
                    for part in parts:
                        node_rows.append({
                            'index': idx,
                            'track_id': row['track_id'],
                            'part': part,
                            'x': row[f'x_{part}'],
                            'y': row[f'y_{part}'],
                        })

                nodes = pd.DataFrame(node_rows)
                # coords = nodes[['x', 'y']].to_numpy(float) ##
                # D = cdist(coords, coords) ##

                # group node table by focal larva row (df index)
                for focal_idx, focal_nodes in nodes.groupby('index'):
                    focal_track = focal_nodes['track_id'].iloc[0]

                    other_nodes = nodes[nodes['track_id'] != focal_track]
                    if other_nodes.empty:
                        continue

                    A = focal_nodes[['x', 'y']].to_numpy(float)      # 3x2 (head/body/tail)
                    B = other_nodes[['x', 'y']].to_numpy(float)      # (3*(n-1))x2

                    D = cdist(A, B)

                    if np.isnan(D).all():
                        continue

                    a, b = np.unravel_index(np.nanargmin(D), D.shape)

                    focal_part = focal_nodes.iloc[a]['part']
                    nearest = other_nodes.iloc[b]

                    interaction = unify_interaction_type(focal_part, nearest['part'])

                    df.at[focal_idx, 'other_id'] = nearest['track_id']
                    df.at[focal_idx, 'closest_node_interaction'] = interaction
                    df.at[focal_idx, 'closest_node_distance'] = D[a, b]

                    # NEW: closest other node to the focal HEAD
                    focal_head = focal_nodes[focal_nodes['part'] == 'head'][['x', 'y']].to_numpy(float)
                    # if focal_head.size == 2: #one row with two values e.g. xy dont want nans 
                    if focal_head.shape[0] != 0:
        
                        Dh = cdist(focal_head, B)  # 1 x (3*(n-1))
                        if not np.isnan(Dh).all():
                            b_h = int(np.nanargmin(Dh))
                            nearest_h = other_nodes.iloc[b_h]
                            df.at[focal_idx, 'head_other_id'] = nearest_h['track_id']
                            df.at[focal_idx, 'closest_node_to_head'] = nearest_h['part']
                            df.at[focal_idx, 'head_distance'] = float(Dh[0, b_h])


                    # approach angle: body->head vs head->(nearest node)
                    v_body_head = np.array([
                        df.at[focal_idx, 'x_head'] - df.at[focal_idx, 'x_body'],
                        df.at[focal_idx, 'y_head'] - df.at[focal_idx, 'y_body']
                    ])

                    v_head_other = np.array([
                        nearest['x'] - df.at[focal_idx, 'x_head'],
                        nearest['y'] - df.at[focal_idx, 'y_head']
                    ])

                    if np.linalg.norm(v_body_head) > 0 and np.linalg.norm(v_head_other) > 0:
                        cos = np.dot(v_body_head, v_head_other) / (
                            np.linalg.norm(v_body_head) * np.linalg.norm(v_head_other)
                        )
                        df.at[focal_idx, 'approach_angle'] = np.degrees(
                            np.arccos(np.clip(cos, -1, 1))
                        )


            dfs.append(df)

        data = pd.concat(dfs, ignore_index=True)

        suffix = f"_{self.shorten_duration}" if self.shorten and self.shorten_duration else ""
        filename = f"nearest_neighbour{suffix}.csv"
        data.to_csv(os.path.join(self.directory, filename), index=False)




    ## FOR RASTA PLOTTING
    def head_head_interaction_type_over_time(self, proximity_threshold=1):

        data = []
        no_contacts = []

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))

        def unify_interaction_type(part1, part2):
            return '_'.join(sorted([part1, part2]))

        def process_track_pair(track_a, track_b, df, track_file):
            results = []
            track_a_data = df[df['track_id'] == track_a]
            track_b_data = df[df['track_id'] == track_b]

            common_frames = sorted(set(track_a_data['frame']).intersection(track_b_data['frame']))
            if not common_frames:
                return results

            for frame in common_frames:
                row_a = track_a_data[track_a_data['frame'] == frame]
                row_b = track_b_data[track_b_data['frame'] == frame]
                if row_a.empty or row_b.empty:
                    continue

                # build coords
                coords_a = {p: row_a[[f'x_{p}', f'y_{p}']].to_numpy().flatten() for p in parts}
                coords_b = {p: row_b[[f'x_{p}', f'y_{p}']].to_numpy().flatten() for p in parts}

                # compute all 9 distances, keep minimum
                min_dist = float('inf')
                min_type = None
                all_dists = []  # (dist, part1, part2, unified_type)
                for part1, part2 in interaction_pairs:
                    dist = np.linalg.norm(coords_a[part1] - coords_b[part2])
                    unified = unify_interaction_type(part1, part2)
                    all_dists.append((dist, part1, part2, unified))

                    if dist < min_dist:
                        min_dist = dist
                        min_type = unified
                
                touching = min_dist < proximity_threshold


                # ---- choose "relevant" interaction type with HH / HT priority ----
                relevant_type = None
                if touching:
                    best_special = None  # (dist, unified_type)

                    for dist, p1, p2, unified in all_dists:
                        if unified not in ('head_head', 'head_tail'):
                            continue
                        if dist < proximity_threshold:
                            if best_special is None or dist < best_special[0]:
                                best_special = (dist, unified)

                    if best_special is not None:
                        # prefer head_head / head_tail if present under threshold
                        relevant_type = best_special[1]
                    else:
                        # fallback: just use the global minimum type
                        relevant_type = min_type


                results.append({
                'file': track_file,
                'frame': frame,
                'Interaction Pair': tuple(sorted((track_a, track_b))),
                'touching': touching,
                'Distance': min_dist if touching else np.nan,
                'Closest Interaction Type': min_type if touching else None,
                'Relevant Interaction Type': relevant_type if touching else None,})

            return results


        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values(by='frame')

            track_ids = df['track_id'].unique()
            track_combinations = list(combinations(track_ids, 2))

            all_results = Parallel(n_jobs=-1)(
                delayed(process_track_pair)(track_a, track_b, df, track_file)
                for track_a, track_b in track_combinations
            )

            flattened_results = [item for sublist in all_results for item in sublist]
            if not flattened_results:
                print(f"No closest-contact frames for {track_file}")
                no_contacts.append(track_file)
                continue

            data.append(pd.DataFrame(flattened_results))

        # placeholders for files with none
        for file in no_contacts:
            data.append(pd.DataFrame([{
                'file': file,
                'frame': np.nan,
                'Interaction Pair': None,
                'touching': False,
                'Distance': np.nan,
                'Closest Interaction Type': None,
                'Relevant Interaction Type': None,
            }]))


        closest_df = pd.concat(data, ignore_index=True)

        if self.shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"closest_contacts_{proximity_threshold}mm{suffix}_overtime.csv"
        closest_df.to_csv(os.path.join(self.directory, filename), index=False)

        return closest_df
    




    def head_approach_angle(self):

        def angle_calculator(vector_A, vector_B):
            # Same helper as in movement_direction
            A = np.array(vector_A, dtype=np.float64)
            B = np.array(vector_B, dtype=np.float64)

            if not np.isnan(A).any() and not np.isnan(B).any():
                mag_A = np.linalg.norm(A)
                mag_B = np.linalg.norm(B)

                if mag_A != 0 and mag_B != 0:
                    dot_product = np.dot(A, B)
                    cos_theta = dot_product / (mag_A * mag_B)
                    cos_theta = np.clip(cos_theta, -1.0, 1.0)
                    theta_radians = np.arccos(cos_theta)
                    theta_degrees = np.degrees(theta_radians)
                    return theta_degrees

            return np.nan
        

        body_parts = ['head', 'body', 'tail']
        dfs = []
        
        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]
            df['file'] = track_file     # ← create column first
            df = df.sort_values(by=['file', 'frame'])

            # BODY-HEAD VECTOR
            df['body_head_dx'] = df['x_head'] - df['x_body']
            df['body_head_dy'] = df['y_head'] - df['y_body']
            
            # INITIALISE COLUMNS
            df['body_body_distance'] = np.nan
            df['other_id'] = np.nan
            df['closest_other_node'] = np.nan
            df['head_other_dx'] = np.nan
            df['head_other_dy'] = np.nan
            df['approach_angle'] = np.nan
            df['closest_other_node_distance'] = np.nan


            for frame, frame_group in df.groupby('frame'):
                if frame_group['track_id'].nunique() != 2:
                    continue

                rows = frame_group.sort_values('track_id')
                row1 = rows.iloc[0]
                row2 = rows.iloc[1]

                idx1 = row1.name
                idx2 = row2.name

                body1 = np.array([row1['x_body'], row1['y_body']], float)
                body2 = np.array([row2['x_body'], row2['y_body']], float)
                body_body_dist = np.linalg.norm(body2 - body1)

                df.at[idx1, 'body_body_distance'] = body_body_dist
                df.at[idx2, 'body_body_distance'] = body_body_dist

                # build node arrays for each larva: [head, body, tail]
                nodes1 = np.array([
                    [row1['x_head'], row1['y_head']],
                    [row1['x_body'], row1['y_body']],
                    [row1['x_tail'], row1['y_tail']],
                ], dtype=float)

                nodes2 = np.array([
                    [row2['x_head'], row2['y_head']],
                    [row2['x_body'], row2['y_body']],
                    [row2['x_tail'], row2['y_tail']],
                ], dtype=float)

                 # head positions
                head1 = nodes1[0]  # larva 1 head
                head2 = nodes2[0]  # larva 2 head

                # --- focal = larva 1, other = larva 2 ---
                diffs_1 = nodes2 - head1           # head1 -> each node of larva 2
                dists_1 = np.linalg.norm(diffs_1, axis=1)

                if not np.isnan(dists_1).all():
                    idx_min_1 = np.nanargmin(dists_1)  # 0=head, 1=body, 2=tail
                    df.at[idx1, 'other_id'] = row2['track_id']
                    df.at[idx1, 'closest_other_node'] = body_parts[idx_min_1]

                    closest_vec_1 = diffs_1[idx_min_1]          # head1 -> closest node on larva 2
                    v_body_head_1 = np.array(
                        [row1['body_head_dx'], row1['body_head_dy']], dtype=float
                    )
                    dist1 = np.linalg.norm(closest_vec_1)
                    df.at[idx1, 'closest_other_node_distance'] = dist1

                    if not (np.isnan(v_body_head_1).any() or np.linalg.norm(v_body_head_1) == 0):
                        angle_1 = angle_calculator(v_body_head_1, closest_vec_1)
                        df.at[idx1, 'head_other_dx'] = closest_vec_1[0]
                        df.at[idx1, 'head_other_dy'] = closest_vec_1[1]
                        df.at[idx1, 'approach_angle'] = angle_1


                # --- focal = larva 2, other = larva 1 ---
                diffs_2 = nodes1 - head2           # head2 -> each node of larva 1
                dists_2 = np.linalg.norm(diffs_2, axis=1)

                if not np.isnan(dists_2).all():
                    idx_min_2 = np.nanargmin(dists_2)
                    df.at[idx2, 'other_id'] = row1['track_id']
                    df.at[idx2, 'closest_other_node'] = body_parts[idx_min_2]

                    closest_vec_2 = diffs_2[idx_min_2]          # head2 -> closest node on larva 1
                    v_body_head_2 = np.array(
                        [row2['body_head_dx'], row2['body_head_dy']], dtype=float
                    )
                    dist2 = np.linalg.norm(closest_vec_2)
                    df.at[idx2, 'closest_other_node_distance'] = dist2

                    if not (np.isnan(v_body_head_2).any() or np.linalg.norm(v_body_head_2) == 0):
                        angle_2 = angle_calculator(v_body_head_2, closest_vec_2)
                        df.at[idx2, 'head_other_dx'] = closest_vec_2[0]
                        df.at[idx2, 'head_other_dy'] = closest_vec_2[1]
                        df.at[idx2, 'approach_angle'] = angle_2
            
            dfs.append(df)
        
        result_df = pd.concat(dfs, ignore_index=True)
        result_df.to_csv(os.path.join(self.directory, "head_head_approach_angles.csv"), index=False)

    



    def head_head_first_contact(self, proximity_threshold=1, window=10):

        data = []

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))

        def heading_angle(body, head, tail):
            """
            Heading defined by tail->body and body->head vectors.
            Returns angle in degrees, 180 = forward.
            """
            v1 = np.array(body) - np.array(tail)   # tail -> body
            v2 = np.array(head) - np.array(body)   # body -> head

            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                return np.nan

            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_theta = np.clip(cos_theta, -1, 1)
            return np.degrees(np.arccos(cos_theta))
        
        def compute_speed_body(row_prev, row_curr):
            dx = row_curr['x_body'] - row_prev['x_body']
            dy = row_curr['y_body'] - row_prev['y_body']
            return np.sqrt(dx*dx + dy*dy)

        def compute_speed_tail(row_prev, row_curr):
            dx = row_curr['x_tail'] - row_prev['x_tail']
            dy = row_curr['y_tail'] - row_prev['y_tail']
            return np.sqrt(dx*dx + dy*dy)

        def compute_speed_head(row_prev, row_curr):
            dx = row_curr['x_head'] - row_prev['x_head']
            dy = row_curr['y_head'] - row_prev['y_head']
            return np.sqrt(dx*dx + dy*dy)

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values('frame')

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            track_a, track_b = track_ids

            df_a = df[df['track_id'] == track_a]
            df_b = df[df['track_id'] == track_b]

            common_frames = sorted(set(df_a['frame']).intersection(df_b['frame']))
            if not common_frames:
                continue

            hh_frame = None

            # ---- find FIRST head–head contact ----
            for frame in common_frames:
                row_a = df_a[df_a['frame'] == frame]
                row_b = df_b[df_b['frame'] == frame]

                if row_a.empty or row_b.empty:
                    continue

                coords_a = {p: row_a[[f'x_{p}', f'y_{p}']].to_numpy().flatten() for p in parts}
                coords_b = {p: row_b[[f'x_{p}', f'y_{p}']].to_numpy().flatten() for p in parts}

                min_dist = np.inf
                min_pair = None

                for p1, p2 in interaction_pairs:
                    dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                    if dist < min_dist:
                        min_dist = dist
                        min_pair = (p1, p2)

                if min_dist < proximity_threshold and set(min_pair) == {'head'}:
                    hh_frame = frame
                    break

            if hh_frame is None:
                continue  # no head–head contact in this file

            start = hh_frame
            end = hh_frame + window
            interaction_min_dist = np.inf


            # ---- extract kinematics after first contact ----
            for frame in range(start, end + 1):
                frame_rows = df[df['frame'] == frame]
                if frame_rows['track_id'].nunique() != 2:
                    continue

                # ---- compute min node-node distance for THIS frame ----
                rows = frame_rows.sort_values('track_id')
                row_a = rows.iloc[0]
                row_b = rows.iloc[1]

                coords_a = {p: np.array([row_a[f'x_{p}'], row_a[f'y_{p}']]) for p in parts}
                coords_b = {p: np.array([row_b[f'x_{p}'], row_b[f'y_{p}']]) for p in parts}

                frame_min_dist = np.inf
                for p1, p2 in interaction_pairs:
                    dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                    if dist < frame_min_dist:
                        frame_min_dist = dist

               


                for _, row in frame_rows.iterrows():
                    body = (row['x_body'], row['y_body'])
                    head = (row['x_head'], row['y_head'])
                    tail = (row['x_tail'], row['y_tail'])

                    angle = heading_angle(body, head, tail)

                    prev = df[
                        (df['track_id'] == row['track_id']) &
                        (df['frame'] == frame - 1)
                    ]

                    if not prev.empty:
                        speed_body = compute_speed_body(prev.iloc[0], row)
                        speed_head = compute_speed_head(prev.iloc[0], row)
                        speed_tail = compute_speed_tail(prev.iloc[0], row)
                    else:
                        speed_body = np.nan
                        speed_head = np.nan
                        speed_tail = np.nan


                    data.append({
                        'file': track_file,
                        'frame': frame,
                        'rel_frame': frame - hh_frame,
                        'track_id': row['track_id'],
                        'speed_body': speed_body,
                        'speed_head': speed_head,
                        'speed_tail': speed_tail,
                        'heading_angle': angle,
                        'min_distance': frame_min_dist 
                    })

        result_df = pd.DataFrame(data)
        result_df.to_csv(
            os.path.join(self.directory, 'head_head_first_contact_kinematics.csv'),
            index=False
        )

        return result_df







    def head_head_contacts_kinematics_over_time(self, proximity_threshold=1, window=10):

        data = []

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))

        def heading_angle(body, head, tail):
            v1 = np.array(body) - np.array(tail)
            v2 = np.array(head) - np.array(body)

            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                return np.nan

            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_theta = np.clip(cos_theta, -1, 1)
            return np.degrees(np.arccos(cos_theta))

        def compute_speed_body(row_prev, row_curr):
            dx = row_curr['x_body'] - row_prev['x_body']
            dy = row_curr['y_body'] - row_prev['y_body']
            return np.sqrt(dx*dx + dy*dy)

        def compute_speed_tail(row_prev, row_curr):
            dx = row_curr['x_tail'] - row_prev['x_tail']
            dy = row_curr['y_tail'] - row_prev['y_tail']
            return np.sqrt(dx*dx + dy*dy)

        def compute_speed_head(row_prev, row_curr):
            dx = row_curr['x_head'] - row_prev['x_head']
            dy = row_curr['y_head'] - row_prev['y_head']
            return np.sqrt(dx*dx + dy*dy)

        def compute_heading_angle(row):
            body = (row['x_body'], row['y_body'])
            head = (row['x_head'], row['y_head'])
            tail = (row['x_tail'], row['y_tail'])
            return heading_angle(body, head, tail)

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values('frame')

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df_a = df[df['track_id'] == track_ids[0]]
            df_b = df[df['track_id'] == track_ids[1]]

            common_frames = sorted(set(df_a['frame']).intersection(df_b['frame']))
            if not common_frames:
                continue

            interaction_number = 0
            next_allowed_frame = -np.inf

            # ---- scan frames sequentially ----
            for frame in common_frames:

                if frame < next_allowed_frame:
                    continue

                row_a = df_a[df_a['frame'] == frame]
                row_b = df_b[df_b['frame'] == frame]
                if row_a.empty or row_b.empty:
                    continue

                coords_a = {p: row_a[[f'x_{p}', f'y_{p}']].to_numpy().flatten() for p in parts}
                coords_b = {p: row_b[[f'x_{p}', f'y_{p}']].to_numpy().flatten() for p in parts}

                min_dist = np.inf
                min_pair = None
                for p1, p2 in interaction_pairs:
                    dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                    if dist < min_dist:
                        min_dist = dist
                        min_pair = (p1, p2)

                # ---- detect new head–head interaction ----
                if min_dist < proximity_threshold and set(min_pair) == {'head'}:
                    interaction_number += 1
                    interaction_frame = frame
                    next_allowed_frame = frame + window + 1


                    # pull initial body xy DIRECTLY
                    row_a0 = df_a[df_a["frame"] == interaction_frame].iloc[0]
                    row_b0 = df_b[df_b["frame"] == interaction_frame].iloc[0]

                    x0_a, y0_a = row_a0["x_body"], row_a0["y_body"]
                    x0_b, y0_b = row_b0["x_body"], row_b0["y_body"]

                    start_pos = {
                        track_ids[0]: (x0_a, y0_a),
                        track_ids[1]: (x0_b, y0_b),
                    }
     
                    # ---- extract kinematics window before and after contact ----
                    for f in range(interaction_frame - window, interaction_frame + window + 1):
                        frame_rows = df[df['frame'] == f]
                        if frame_rows['track_id'].nunique() != 2:
                            continue

                        rows = frame_rows.sort_values('track_id')
                        row_a = rows.iloc[0]
                        row_b = rows.iloc[1]

                        coords_a = {p: np.array([row_a[f'x_{p}'], row_a[f'y_{p}']]) for p in parts}
                        coords_b = {p: np.array([row_b[f'x_{p}'], row_b[f'y_{p}']]) for p in parts}


                        frame_min_dist = np.inf
                        for p1, p2 in interaction_pairs:
                            dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                            if dist < frame_min_dist:
                                frame_min_dist = dist

                        for _, row in frame_rows.iterrows():
                            angle = compute_heading_angle(row)

                            prev = df[
                                (df['track_id'] == row['track_id']) &
                                (df['frame'] == f - 1)
                            ]

                            speed_body = (
                                compute_speed_body(prev.iloc[0], row)
                                if not prev.empty else np.nan
                            )

                            speed_head = (
                                compute_speed_head(prev.iloc[0], row)
                                if not prev.empty else np.nan
                            )

                            speed_tail = (
                                compute_speed_tail(prev.iloc[0], row)
                                if not prev.empty else np.nan
                            )

                            previous_angle = (
                                compute_heading_angle(prev.iloc[0])
                                if not prev.empty else np.nan
                            )

                            heading_angle_change = (
                                abs(angle - previous_angle)
                                if not np.isnan(angle) and not np.isnan(previous_angle)
                                else np.nan
                            )

                            x0, y0 = start_pos[row['track_id']]
                            dist_from_start = np.sqrt(
                                (row['x_body'] - x0)**2 +
                                (row['y_body'] - y0)**2
                            )

                            data.append({
                                'file': track_file,
                                'interaction_number': interaction_number,
                                'frame': f,
                                'rel_frame': f - interaction_frame,
                                'rel_time_seconds': f - interaction_frame,
                                'track_id': row['track_id'],
                                'speed_body': speed_body,
                                'speed_head': speed_head,
                                'speed_tail': speed_tail,
                                'heading_angle': angle,
                                'heading_angle_change': heading_angle_change,
                                'min_distance': frame_min_dist,
                                'dist_from_start': dist_from_start,
                                # coordinates for trajectory plotting
                                'x_head': row['x_head'],
                                'y_head': row['y_head'],
                                'x_body': row['x_body'],
                                'y_body': row['y_body'],
                                'x_tail': row['x_tail'],
                                'y_tail': row['y_tail'],
                            })

        result_df = pd.DataFrame(data)
        result_df.to_csv(
            os.path.join(self.directory, 'head_head_contacts_kinematics_over_time.csv'),
            index=False
        )

        return result_df




    def head_head_contacts_kinematics_over_time_nocontacts(self, proximity_threshold=1, window=10):

        data = []

        parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(parts, parts))

        def heading_angle(body, head, tail):
            v1 = np.array(body) - np.array(tail)
            v2 = np.array(head) - np.array(body)

            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                return np.nan

            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_theta = np.clip(cos_theta, -1, 1)
            return np.degrees(np.arccos(cos_theta))

        def compute_speed_body(row_prev, row_curr):
            dx = row_curr['x_body'] - row_prev['x_body']
            dy = row_curr['y_body'] - row_prev['y_body']
            return np.sqrt(dx*dx + dy*dy)

        def compute_speed_tail(row_prev, row_curr):
            dx = row_curr['x_tail'] - row_prev['x_tail']
            dy = row_curr['y_tail'] - row_prev['y_tail']
            return np.sqrt(dx*dx + dy*dy)

        def compute_speed_head(row_prev, row_curr):
            dx = row_curr['x_head'] - row_prev['x_head']
            dy = row_curr['y_head'] - row_prev['y_head']
            return np.sqrt(dx*dx + dy*dy)

        def compute_heading_angle(row):
            body = (row['x_body'], row['y_body'])
            head = (row['x_head'], row['y_head'])
            tail = (row['x_tail'], row['y_tail'])
            return heading_angle(body, head, tail)

        def compute_approach_angle(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            focal_head = np.array([row_focal['x_head'], row_focal['y_head']], dtype=float)
            other_nodes = np.array([
                [row_other['x_head'], row_other['y_head']],
                [row_other['x_body'], row_other['y_body']],
                [row_other['x_tail'], row_other['y_tail']]
            ], dtype=float)

            head_to_other_nodes = other_nodes - focal_head
            distances = np.linalg.norm(head_to_other_nodes, axis=1)

            if np.isnan(distances).all():
                return np.nan

            closest_vec = head_to_other_nodes[np.nanargmin(distances)]

            if np.isnan(body_head_vec).any() or np.isnan(closest_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            closest_mag = np.linalg.norm(closest_vec)

            if body_head_mag == 0 or closest_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, closest_vec) / (body_head_mag * closest_mag)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        def compute_approach_angle_head(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            head_to_other_head_vec = np.array([
                row_other['x_head'] - row_focal['x_head'],
                row_other['y_head'] - row_focal['y_head']
            ], dtype=float)

            if np.isnan(body_head_vec).any() or np.isnan(head_to_other_head_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            head_to_other_head_mag = np.linalg.norm(head_to_other_head_vec)

            if body_head_mag == 0 or head_to_other_head_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, head_to_other_head_vec) / (
                body_head_mag * head_to_other_head_mag
            )
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        def compute_min_distance(row_a, row_b):
            coords_a = {p: np.array([row_a[f'x_{p}'], row_a[f'y_{p}']]) for p in parts}
            coords_b = {p: np.array([row_b[f'x_{p}'], row_b[f'y_{p}']]) for p in parts}

            min_dist = np.inf
            min_pair = None

            for p1, p2 in interaction_pairs:
                dist = np.linalg.norm(coords_a[p1] - coords_b[p2])
                if dist < min_dist:
                    min_dist = dist
                    min_pair = (p1, p2)

            return min_dist, min_pair

        def first_no_contact_frame(df_a, df_b, common_frames, interaction_frame):
            for f in common_frames:
                if f <= interaction_frame:
                    continue

                row_a = df_a[df_a['frame'] == f]
                row_b = df_b[df_b['frame'] == f]
                if row_a.empty or row_b.empty:
                    continue

                frame_min_dist, _ = compute_min_distance(row_a.iloc[0], row_b.iloc[0])

                # after-window starts only once every node-node distance is > threshold
                if frame_min_dist > proximity_threshold:
                    return f

            return None

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file].sort_values('frame')

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df_a = df[df['track_id'] == track_ids[0]]
            df_b = df[df['track_id'] == track_ids[1]]

            common_frames = sorted(set(df_a['frame']).intersection(df_b['frame']))
            if not common_frames:
                continue

            interaction_number = 0
            next_allowed_frame = -np.inf

            # ---- scan frames sequentially ----
            for frame in common_frames:

                if frame < next_allowed_frame:
                    continue

                row_a = df_a[df_a['frame'] == frame]
                row_b = df_b[df_b['frame'] == frame]
                if row_a.empty or row_b.empty:
                    continue

                min_dist, min_pair = compute_min_distance(row_a.iloc[0], row_b.iloc[0])

                # ---- detect new head-head interaction ----
                if min_dist < proximity_threshold and set(min_pair) == {'head'}:
                    interaction_frame = frame
                    no_contact_frame = first_no_contact_frame(
                        df_a,
                        df_b,
                        common_frames,
                        interaction_frame
                    )

                    if no_contact_frame is None:
                        continue

                    interaction_number += 1
                    next_allowed_frame = no_contact_frame + window + 1

                    # pull initial head xy from the first no-contact frame
                    row_a0 = df_a[df_a["frame"] == no_contact_frame].iloc[0]
                    row_b0 = df_b[df_b["frame"] == no_contact_frame].iloc[0]

                    x0_a, y0_a = row_a0["x_head"], row_a0["y_head"]
                    x0_b, y0_b = row_b0["x_head"], row_b0["y_head"]

                    start_pos = {
                        track_ids[0]: (x0_a, y0_a),
                        track_ids[1]: (x0_b, y0_b),
                    }

                    before_frames = range(interaction_frame - window, interaction_frame)
                    after_frames = range(no_contact_frame, no_contact_frame + window + 1)
                    frames_to_extract = list(before_frames) + list(after_frames)

                    # ---- extract before contact and after the first no-contact frame ----
                    for f in frames_to_extract:
                        frame_rows = df[df['frame'] == f]
                        if frame_rows['track_id'].nunique() != 2:
                            continue

                        rows = frame_rows.sort_values('track_id')
                        row_a = rows.iloc[0]
                        row_b = rows.iloc[1]

                        frame_min_dist, _ = compute_min_distance(row_a, row_b)
                        head_distance = np.sqrt(
                            (row_a['x_head'] - row_b['x_head'])**2 +
                            (row_a['y_head'] - row_b['y_head'])**2
                        )

                        if f < interaction_frame:
                            rel_frame = f - interaction_frame
                        else:
                            rel_frame = f - no_contact_frame

                        for _, row in frame_rows.iterrows():
                            angle = compute_heading_angle(row)
                            other_row = row_b if row['track_id'] == row_a['track_id'] else row_a
                            approach_angle = compute_approach_angle(row, other_row)
                            approach_angle_head = compute_approach_angle_head(row, other_row)

                            prev = df[
                                (df['track_id'] == row['track_id']) &
                                (df['frame'] == f - 1)
                            ]

                            speed_body = (
                                compute_speed_body(prev.iloc[0], row)
                                if not prev.empty else np.nan
                            )

                            speed_head = (
                                compute_speed_head(prev.iloc[0], row)
                                if not prev.empty else np.nan
                            )

                            speed_tail = (
                                compute_speed_tail(prev.iloc[0], row)
                                if not prev.empty else np.nan
                            )

                            previous_angle = (
                                compute_heading_angle(prev.iloc[0])
                                if not prev.empty else np.nan
                            )

                            heading_angle_change = (
                                abs(angle - previous_angle)
                                if not np.isnan(angle) and not np.isnan(previous_angle)
                                else np.nan
                            )

                            x0, y0 = start_pos[row['track_id']]
                            dist_from_start = np.sqrt(
                                (row['x_head'] - x0)**2 +
                                (row['y_head'] - y0)**2
                            )

                            data.append({
                                'file': track_file,
                                'interaction_number': interaction_number,
                                'interaction_frame': interaction_frame,
                                'no_contact_frame': no_contact_frame,
                                'frame': f,
                                'rel_frame': rel_frame,
                                'rel_time_seconds': rel_frame,
                                'track_id': row['track_id'],
                                'speed_body': speed_body,
                                'speed_head': speed_head,
                                'speed_tail': speed_tail,
                                'heading_angle': angle,
                                'heading_angle_change': heading_angle_change,
                                'approach_angle': approach_angle,
                                'approach_angle_head': approach_angle_head,
                                'min_distance': frame_min_dist,
                                'head_distance': head_distance,
                                'dist_from_start': dist_from_start,
                                # coordinates for trajectory plotting
                                'x_head': row['x_head'],
                                'y_head': row['y_head'],
                                'x_body': row['x_body'],
                                'y_body': row['y_body'],
                                'x_tail': row['x_tail'],
                                'y_tail': row['y_tail'],
                            })

        result_df = pd.DataFrame(data)

        if not result_df.empty:
            group_cols = ['file', 'interaction_number', 'track_id']
            result_df = result_df.sort_values(group_cols + ['rel_frame']).copy()

            result_df['directional_alignment_cosine'] = np.nan
            result_df['track0_projection_onto_track1'] = np.nan

            for _, event in result_df.groupby(['file', 'interaction_number']):
                track_ids = sorted(event['track_id'].dropna().unique())
                if len(track_ids) != 2:
                    continue

                track0, track1 = track_ids
                track0_steps = (
                    event[event['track_id'] == track0]
                    .sort_values('rel_frame')
                    .set_index('rel_frame')[['x_body', 'y_body']]
                    .diff()
                )
                track1_steps = (
                    event[event['track_id'] == track1]
                    .sort_values('rel_frame')
                    .set_index('rel_frame')[['x_body', 'y_body']]
                    .diff()
                )

                common_rel_frames = track0_steps.index.intersection(track1_steps.index)
                for rel_frame in common_rel_frames:
                    track0_vec = track0_steps.loc[rel_frame].to_numpy(dtype=float)
                    track1_vec = track1_steps.loc[rel_frame].to_numpy(dtype=float)

                    if not (
                        np.isfinite(track0_vec).all() and
                        np.isfinite(track1_vec).all()
                    ):
                        continue

                    track0_norm = np.linalg.norm(track0_vec)
                    track1_norm = np.linalg.norm(track1_vec)
                    if track0_norm == 0 or track1_norm == 0:
                        continue

                    directional_alignment = (
                        np.dot(track0_vec, track1_vec) /
                        (track0_norm * track1_norm)
                    )
                    track1_unit_vec = track1_vec / track1_norm
                    track0_projection = np.dot(track0_vec, track1_unit_vec)

                    row_mask = (
                        (result_df['file'] == event['file'].iloc[0]) &
                        (result_df['interaction_number'] == event['interaction_number'].iloc[0]) &
                        (result_df['rel_frame'] == rel_frame)
                    )
                    result_df.loc[row_mask, 'directional_alignment_cosine'] = directional_alignment
                    result_df.loc[row_mask, 'track0_projection_onto_track1'] = track0_projection

            dx_head = result_df.groupby(group_cols)['x_head'].diff()
            dy_head = result_df.groupby(group_cols)['y_head'].diff()
            result_df['step_distance_head'] = np.sqrt(dx_head**2 + dy_head**2)
            result_df['step_distance_head'] = result_df['step_distance_head'].fillna(0)
            result_df['cum_distance_start'] = result_df.groupby(group_cols)['step_distance_head'].cumsum()

            result_df['cum_distance_0'] = np.nan
            result_df['distance_from_0'] = np.nan
            for _, idx in result_df.groupby(group_cols).groups.items():
                group = result_df.loc[idx].sort_values('rel_frame')

                if not (group['rel_frame'] == 0).any():
                    continue

                zero_idx = group.index[group['rel_frame'] == 0][0]
                zero_x = result_df.at[zero_idx, 'x_head']
                zero_y = result_df.at[zero_idx, 'y_head']

                result_df.at[zero_idx, 'cum_distance_0'] = 0
                result_df.loc[group.index, 'distance_from_0'] = np.sqrt(
                    (group['x_head'] - zero_x)**2 +
                    (group['y_head'] - zero_y)**2
                )

                after = group[group['rel_frame'] >= 0]
                after_steps = after['step_distance_head'].copy()
                after_steps.iloc[0] = 0
                result_df.loc[after.index, 'cum_distance_0'] = after_steps.cumsum()

                before = group[group['rel_frame'] <= 0].sort_values('rel_frame', ascending=False)
                backward_steps = np.sqrt(
                    before['x_head'].diff()**2 + before['y_head'].diff()**2
                ).fillna(0)
                result_df.loc[before.index, 'cum_distance_0'] = backward_steps.cumsum()

            result_df = result_df.drop(columns=['step_distance_head'])

        result_df.to_csv(
            os.path.join(self.directory, f'head_head_contacts_kinematics_over_time_nocontacts_ref-window{window}.csv'),
            index=False
        )

        return result_df






    # METHOD HEAD_HEAD_CONTACTS_KINEMATICS_OVER_TIME_NOCONTACTS_2: KINEMATICS BEFORE AND AFTER CONTACT BOUTS THAT INCLUDE A HEAD-HEAD CONTACT
    # version 2 of head_head_contacts_kinematics_over_time_nocontacts: the windows are anchored to the whole
    # contact bout instead of to the first head-head frame, so no frame in a window is inside a contact
    # run after digging_mask + conversion

    def head_head_contacts_kinematics_over_time_nocontacts_2(self, contact_threshold=1, end_threshold=1.5, window=10):

        """
        1. Contact bouts (any node-node type), same rule as first_interaction:
           - a bout starts on the first frame where any node-node distance is < contact_threshold (mm)
           - it ends on the first frame where every node-node distance is > end_threshold (mm)
           - frames without both larvae, or with a missing node, cannot end a bout
        2. Windows are anchored to the bout, not to the first head-head frame:
           - before: the `window` frames up to the bout start, rel_frame -window..-1 (-1 = last frame before touching)
           - after: the bout end frame + `window` frames, rel_frame 0..window (0 = first frame apart)
           - a side is only extracted if the frame just before its anchor was tracked for both larvae
             (onset_observed / end_observed), i.e. the start / end of the bout was actually seen
        3. Windows are cut short at the neighbouring bout (before_truncated / after_truncated),
           so frames inside or beyond another contact are never included
        4. Every bout where head-head is the closest pair (< contact_threshold) on at least one frame is kept.
           initial_type / starts_head_head give the closest node pair on the first contact frame:
           filter starts_head_head == True for bouts that began head-head.

        interaction_frame = bout start and no_contact_frame = bout end, so the columns line up with the
        original method. Everything after the event selection (kinematics, alignment, distances) is unchanged.
        Output: head_head_contacts_kinematics_over_time_nocontacts_2_ref-window{window}.csv
        """

        data = []

        parts = ['head', 'body', 'tail']

        def heading_angle(body, head, tail):
            v1 = np.array(body) - np.array(tail)
            v2 = np.array(head) - np.array(body)

            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                return np.nan

            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_theta = np.clip(cos_theta, -1, 1)
            return np.degrees(np.arccos(cos_theta))

        def compute_speed(row_prev, row_curr, part):
            dx = row_curr[f'x_{part}'] - row_prev[f'x_{part}']
            dy = row_curr[f'y_{part}'] - row_prev[f'y_{part}']
            return np.sqrt(dx*dx + dy*dy)

        def compute_heading_angle(row):
            body = (row['x_body'], row['y_body'])
            head = (row['x_head'], row['y_head'])
            tail = (row['x_tail'], row['y_tail'])
            return heading_angle(body, head, tail)

        def compute_approach_angle(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            focal_head = np.array([row_focal['x_head'], row_focal['y_head']], dtype=float)
            other_nodes = np.array([
                [row_other['x_head'], row_other['y_head']],
                [row_other['x_body'], row_other['y_body']],
                [row_other['x_tail'], row_other['y_tail']]
            ], dtype=float)

            head_to_other_nodes = other_nodes - focal_head
            distances = np.linalg.norm(head_to_other_nodes, axis=1)

            if np.isnan(distances).all():
                return np.nan

            closest_vec = head_to_other_nodes[np.nanargmin(distances)]

            if np.isnan(body_head_vec).any() or np.isnan(closest_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            closest_mag = np.linalg.norm(closest_vec)

            if body_head_mag == 0 or closest_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, closest_vec) / (body_head_mag * closest_mag)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        def compute_approach_angle_head(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            head_to_other_head_vec = np.array([
                row_other['x_head'] - row_focal['x_head'],
                row_other['y_head'] - row_focal['y_head']
            ], dtype=float)

            if np.isnan(body_head_vec).any() or np.isnan(head_to_other_head_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            head_to_other_head_mag = np.linalg.norm(head_to_other_head_vec)

            if body_head_mag == 0 or head_to_other_head_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, head_to_other_head_vec) / (
                body_head_mag * head_to_other_head_mag
            )
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        n_bouts_total = 0

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df = df.drop_duplicates(subset=['frame', 'track_id'])
            df_a = df[df['track_id'] == track_ids[0]].set_index('frame').sort_index()
            df_b = df[df['track_id'] == track_ids[1]].set_index('frame').sort_index()

            # frames where both larvae are present
            frames = np.array(sorted(set(df_a.index).intersection(df_b.index)))
            if len(frames) == 0:
                continue

            # ---- all 9 node-node distances per frame (larva a node x larva b node) ----
            nodes_a = np.stack([df_a.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            nodes_b = np.stack([df_b.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)

            dists = np.linalg.norm(nodes_a[:, :, None, :] - nodes_b[:, None, :, :], axis=3).reshape(len(frames), 9)
            measured = np.isfinite(dists)
            dists = np.where(measured, dists, np.inf)
            min_dist = dists.min(axis=1)
            min_idx = dists.argmin(axis=1)

            touching = min_dist < contact_threshold                      # starts a bout
            apart = measured.all(axis=1) & (min_dist > end_threshold)    # ends a bout (every node must be tracked)
            head_head = touching & (min_idx == 0)                        # head-head is the closest pair (index 0 = head x head)

            # ---- 1. contact bouts: (start index, end index), end index = first frame apart ----
            bouts = []
            start_i = None
            for i in range(len(frames)):
                if start_i is None:
                    if touching[i]:
                        start_i = i
                elif apart[i]:
                    bouts.append((start_i, i))
                    start_i = None

            if start_i is not None:
                bouts.append((start_i, None))  # still touching when the tracks end

            n_bouts_total += len(bouts)
            interaction_number = 0

            for bout_i, (start_i, end_i) in enumerate(bouts):

                # ---- 4. keep bouts with a head-head contact, record how the bout started ----
                stop_i = end_i if end_i is not None else len(frames)
                head_head_idx = np.flatnonzero(head_head[start_i:stop_i])
                if len(head_head_idx) == 0:
                    continue

                interaction_number += 1

                onset_frame = frames[start_i]
                end_frame = frames[end_i] if end_i is not None else np.nan
                first_head_head_frame = frames[start_i + head_head_idx[0]]

                node_a = parts[min_idx[start_i] // 3]
                node_b = parts[min_idx[start_i] % 3]
                initial_type = '_'.join(sorted([node_a, node_b]))

                # the frame just before each anchor must be tracked, otherwise the start / end was not seen
                onset_observed = bool(start_i > 0 and frames[start_i - 1] == onset_frame - 1)
                end_observed = bool(end_i is not None and frames[end_i - 1] == end_frame - 1)

                prev_end_i = bouts[bout_i - 1][1] if bout_i > 0 else None
                next_start_i = bouts[bout_i + 1][0] if bout_i + 1 < len(bouts) else None

                frames_since_prev_bout = onset_frame - frames[prev_end_i] if prev_end_i is not None else np.nan
                frames_to_next_bout = (
                    frames[next_start_i] - end_frame
                    if next_start_i is not None and end_i is not None else np.nan
                )

                # ---- 2 + 3. windows anchored to the bout, cut short at the neighbouring bout ----
                before_idx = []
                before_truncated = False
                if onset_observed:
                    lo = int(np.searchsorted(frames, onset_frame - window, side='left'))
                    if prev_end_i is not None and prev_end_i > lo:
                        lo = prev_end_i
                        before_truncated = True
                    before_idx = list(range(lo, start_i))

                after_idx = []
                after_truncated = False
                if end_observed:
                    hi = int(np.searchsorted(frames, end_frame + window, side='right'))
                    if next_start_i is not None and next_start_i < hi:
                        hi = next_start_i
                        after_truncated = True
                    after_idx = list(range(end_i, hi))

                # initial head xy from the first frame apart
                if end_observed:
                    start_pos = {
                        track_ids[0]: (df_a.at[end_frame, 'x_head'], df_a.at[end_frame, 'y_head']),
                        track_ids[1]: (df_b.at[end_frame, 'x_head'], df_b.at[end_frame, 'y_head']),
                    }
                else:
                    start_pos = {track_ids[0]: (np.nan, np.nan), track_ids[1]: (np.nan, np.nan)}

                # ---- extract before the bout and from the first frame apart ----
                for i in before_idx + after_idx:
                    f = frames[i]
                    rel_frame = f - onset_frame if i < start_i else f - end_frame

                    row_a = df_a.loc[f]
                    row_b = df_b.loc[f]

                    head_distance = np.sqrt(
                        (row_a['x_head'] - row_b['x_head'])**2 +
                        (row_a['y_head'] - row_b['y_head'])**2
                    )

                    for row, other_row, df_own in ((row_a, row_b, df_a), (row_b, row_a, df_b)):
                        angle = compute_heading_angle(row)
                        approach_angle = compute_approach_angle(row, other_row)
                        approach_angle_head = compute_approach_angle_head(row, other_row)

                        prev = df_own.loc[f - 1] if (f - 1) in df_own.index else None

                        speed_body = compute_speed(prev, row, 'body') if prev is not None else np.nan
                        speed_head = compute_speed(prev, row, 'head') if prev is not None else np.nan
                        speed_tail = compute_speed(prev, row, 'tail') if prev is not None else np.nan
                        previous_angle = compute_heading_angle(prev) if prev is not None else np.nan

                        heading_angle_change = (
                            abs(angle - previous_angle)
                            if not np.isnan(angle) and not np.isnan(previous_angle)
                            else np.nan
                        )

                        x0, y0 = start_pos[row['track_id']]
                        dist_from_start = np.sqrt(
                            (row['x_head'] - x0)**2 +
                            (row['y_head'] - y0)**2
                        )

                        data.append({
                            'file': track_file,
                            'interaction_number': interaction_number,
                            'interaction_frame': onset_frame,      # bout start (first frame touching, any node pair)
                            'no_contact_frame': end_frame,         # bout end (first frame apart)
                            'frame': f,
                            'rel_frame': rel_frame,
                            'rel_time_seconds': rel_frame,
                            'track_id': row['track_id'],
                            'speed_body': speed_body,
                            'speed_head': speed_head,
                            'speed_tail': speed_tail,
                            'heading_angle': angle,
                            'heading_angle_change': heading_angle_change,
                            'approach_angle': approach_angle,
                            'approach_angle_head': approach_angle_head,
                            'min_distance': min_dist[i],
                            'head_distance': head_distance,
                            'dist_from_start': dist_from_start,
                            # coordinates for trajectory plotting
                            'x_head': row['x_head'],
                            'y_head': row['y_head'],
                            'x_body': row['x_body'],
                            'y_body': row['y_body'],
                            'x_tail': row['x_tail'],
                            'y_tail': row['y_tail'],
                            # bout information (new in _2)
                            'bout_number': bout_i + 1,                          # among all contact bouts in the file
                            'initial_type': initial_type,                       # closest node pair on the first contact frame
                            'starts_head_head': initial_type == 'head_head',
                            'first_head_head_frame': first_head_head_frame,
                            'frames_to_first_head_head': first_head_head_frame - onset_frame,
                            'contact_duration_frames': end_frame - onset_frame,
                            'onset_observed': onset_observed,
                            'end_observed': end_observed,
                            'before_truncated': before_truncated,
                            'after_truncated': after_truncated,
                            'frames_since_prev_bout': frames_since_prev_bout,   # frames apart before this bout
                            'frames_to_next_bout': frames_to_next_bout,         # frames apart after this bout
                        })

        result_df = pd.DataFrame(data)

        if not result_df.empty:
            event_cols = ['file', 'interaction_number']
            group_cols = event_cols + ['track_id']
            result_df = result_df.sort_values(group_cols + ['rel_frame']).reset_index(drop=True)

            # ---- directional alignment of the two larvae (body step vectors, as in the original) ----
            steps = result_df[event_cols + ['rel_frame', 'track_id']].copy()
            body_steps = result_df.groupby(group_cols)[['x_body', 'y_body']].diff()
            steps['dx'] = body_steps['x_body']
            steps['dy'] = body_steps['y_body']
            is_track0 = steps['track_id'] == steps.groupby(event_cols)['track_id'].transform('min')

            key = event_cols + ['rel_frame']
            both = steps[is_track0].merge(steps[~is_track0], on=key, suffixes=('_0', '_1'))

            dot = both['dx_0'] * both['dx_1'] + both['dy_0'] * both['dy_1']
            track0_norm = np.hypot(both['dx_0'], both['dy_0'])
            track1_norm = np.hypot(both['dx_1'], both['dy_1'])
            valid = (track0_norm > 0) & (track1_norm > 0)

            both['directional_alignment_cosine'] = (dot / (track0_norm * track1_norm)).where(valid)
            both['track0_projection_onto_track1'] = (dot / track1_norm).where(valid)

            result_df = result_df.merge(
                both[key + ['directional_alignment_cosine', 'track0_projection_onto_track1']],
                on=key,
                how='left'
            )

            # ---- cumulative / straight-line head distances (as in the original) ----
            dx_head = result_df.groupby(group_cols)['x_head'].diff()
            dy_head = result_df.groupby(group_cols)['y_head'].diff()
            result_df['step_distance_head'] = np.sqrt(dx_head**2 + dy_head**2)
            result_df['step_distance_head'] = result_df['step_distance_head'].fillna(0)
            result_df['cum_distance_start'] = result_df.groupby(group_cols)['step_distance_head'].cumsum()

            result_df['cum_distance_0'] = np.nan
            result_df['distance_from_0'] = np.nan
            for _, idx in result_df.groupby(group_cols).groups.items():
                group = result_df.loc[idx].sort_values('rel_frame')

                if not (group['rel_frame'] == 0).any():
                    continue

                zero_idx = group.index[group['rel_frame'] == 0][0]
                zero_x = result_df.at[zero_idx, 'x_head']
                zero_y = result_df.at[zero_idx, 'y_head']

                result_df.at[zero_idx, 'cum_distance_0'] = 0
                result_df.loc[group.index, 'distance_from_0'] = np.sqrt(
                    (group['x_head'] - zero_x)**2 +
                    (group['y_head'] - zero_y)**2
                )

                after = group[group['rel_frame'] >= 0]
                after_steps = after['step_distance_head'].copy()
                after_steps.iloc[0] = 0
                result_df.loc[after.index, 'cum_distance_0'] = after_steps.cumsum()

                before = group[group['rel_frame'] <= 0].sort_values('rel_frame', ascending=False)
                backward_steps = np.sqrt(
                    before['x_head'].diff()**2 + before['y_head'].diff()**2
                ).fillna(0)
                result_df.loc[before.index, 'cum_distance_0'] = backward_steps.cumsum()

            result_df = result_df.drop(columns=['step_distance_head'])

            events = result_df.drop_duplicates(subset=event_cols)
            print(
                f"{len(events)} of {n_bouts_total} contact bouts include a head-head contact, "
                f"{int(events['starts_head_head'].sum())} of them start head-head"
            )
        else:
            print(f"No contact bouts with a head-head contact ({n_bouts_total} contact bouts in total)")

        filename = f'head_head_contacts_kinematics_over_time_nocontacts_2_ref-window{window}.csv'
        result_df.to_csv(os.path.join(self.directory, filename), index=False)
        print(f"Saved: {os.path.join(self.directory, filename)}")

        return result_df




    # METHOD FILTERING_FIRST_HEAD_HEAD: KEEPS ONLY THE FILES WHERE THE FIRST INTERACTION STARTS HEAD-HEAD
    # first interaction = the first contact bout in the file (any node-node type), found with the same rule as
    # head_head_contacts_kinematics, so the bout tested here is bout 1 there
    # run after digging_mask + conversion (+ filtering_files), before head_head_contacts_kinematics

    def filtering_first_head_head(self, contact_threshold=1, end_threshold=1.5):

        """
        For each file, find the first interaction between the two larvae and keep the file only if that
        interaction starts head-head.
        - the first interaction starts on the first frame where any node-node distance is < contact_threshold (mm)
        - it starts head-head if head-head is the closest node pair on that frame
        - it ends on the first frame where every node-node distance is > end_threshold (mm)
        - files without exactly two track ids are not kept (head_head_contacts_kinematics skips them as well)

        Files that do not pass are removed from track_files / matching_pairs / track_data, as in filtering_files,
        so every method run after this one only sees the files that passed.

        Output: first_head_head_files.csv, one row per file
            passed_filter            Y = the first interaction starts head-head
            outcome                  first_head_head / first_other / no_contact / not_two_larvae
            first_interaction_frame  first contact frame (= interaction_frame of bout 1 in the kinematics csv)
            no_contact_frame         first frame apart (empty if the larvae are still touching when the tracks end)
            initial_type             closest node pair on the first contact frame
            track_1_node, track_2_node   node of the lower / higher track id in that pair
            initial_distance         their distance on that frame (mm)
            onset_observed           the frame just before the first contact was tracked for both larvae.
                                     False = they were already touching when first seen together, so the start
                                     of the contact was not seen (and the kinematics have no before window)
        """

        parts = ['head', 'body', 'tail']

        results = []
        included_track_files = []
        included_matching_pairs = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            result = {
                'file_name': track_file,
                'passed_filter': 'N',
                'outcome': 'no_contact',
                'first_interaction_frame': np.nan,
                'no_contact_frame': np.nan,
                'initial_type': None,
                'track_1_node': None,
                'track_2_node': None,
                'initial_distance': np.nan,
                'onset_observed': None,
            }

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                print(f"{track_file}: {len(track_ids)} track ids, not kept")
                result['outcome'] = 'not_two_larvae'
                results.append(result)
                continue

            df = df.drop_duplicates(subset=['frame', 'track_id'])
            df_a = df[df['track_id'] == track_ids[0]].set_index('frame').sort_index()
            df_b = df[df['track_id'] == track_ids[1]].set_index('frame').sort_index()

            # frames where both larvae are present
            frames = np.array(sorted(set(df_a.index).intersection(df_b.index)))
            if len(frames) == 0:
                results.append(result)
                continue

            # ---- all 9 node-node distances per frame (larva a node x larva b node) ----
            nodes_a = np.stack([df_a.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            nodes_b = np.stack([df_b.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)

            dists = np.linalg.norm(nodes_a[:, :, None, :] - nodes_b[:, None, :, :], axis=3).reshape(len(frames), 9)
            measured = np.isfinite(dists)
            dists = np.where(measured, dists, np.inf)
            min_dist = dists.min(axis=1)
            min_idx = dists.argmin(axis=1)

            touching = min_dist < contact_threshold                      # starts a bout
            apart = measured.all(axis=1) & (min_dist > end_threshold)    # ends a bout (every node must be tracked)

            if not touching.any():
                results.append(result)
                continue

            # ---- the first contact bout: first frame touching -> first later frame apart ----
            start_i = int(np.argmax(touching))
            later_apart = np.flatnonzero(apart[start_i + 1:])
            end_i = start_i + 1 + int(later_apart[0]) if len(later_apart) > 0 else None

            onset_frame = frames[start_i]
            node_a = parts[min_idx[start_i] // 3]
            node_b = parts[min_idx[start_i] % 3]
            initial_type = '_'.join(sorted([node_a, node_b]))
            passed_filter = initial_type == 'head_head'

            result.update({
                'passed_filter': 'Y' if passed_filter else 'N',
                'outcome': 'first_head_head' if passed_filter else 'first_other',
                'first_interaction_frame': onset_frame,
                'no_contact_frame': frames[end_i] if end_i is not None else np.nan,
                'initial_type': initial_type,
                'track_1_node': node_a,
                'track_2_node': node_b,
                'initial_distance': min_dist[start_i],
                'onset_observed': bool(start_i > 0 and frames[start_i - 1] == onset_frame - 1),
            })
            results.append(result)

            if passed_filter:
                included_track_files.append(track_file)
                included_matching_pairs.append(match)

        first_head_head_files = pd.DataFrame(results)
        if not first_head_head_files.empty:
            for col in ['first_interaction_frame', 'no_contact_frame']:
                first_head_head_files[col] = first_head_head_files[col].astype('Int64')
        first_head_head_files.to_csv(os.path.join(self.directory, 'first_head_head_files.csv'), index=False)

        self.track_files = included_track_files
        self.matching_pairs = included_matching_pairs
        self.track_data = {
            track_file: self.track_data[track_file]
            for track_file in included_track_files
        }

        print(f"Saved first head-head filter to: {os.path.join(self.directory, 'first_head_head_files.csv')}")
        print(f"Included {len(included_track_files)} of {len(results)} files (first interaction starts head-head).")
        if not first_head_head_files.empty:
            print(first_head_head_files['outcome'].value_counts().to_string())
            kept = first_head_head_files[first_head_head_files['passed_filter'] == 'Y']
            n_unseen = int((kept['onset_observed'] == False).sum())
            if n_unseen > 0:
                print(f"{n_unseen} of the included files: the larvae were already touching when first seen together (onset_observed = False)")

        return first_head_head_files




    # METHOD HEAD_HEAD_CONTACTS_KINEMATICS: KINEMATICS BEFORE AND AFTER CONTACT BOUTS THAT INCLUDE A HEAD-HEAD CONTACT
    # same as head_head_contacts_kinematics_over_time_nocontacts_2, with its own output file
    # run after digging_mask + conversion and after filtering_first_head_head

    def head_head_contacts_kinematics(self, contact_threshold=1, end_threshold=1.5, window=10, stop_at_next_contact=True):

        """
        Same kinematics as head_head_contacts_kinematics_over_time_nocontacts_2: everything below is unchanged,
        only the method name and the output file differ.
        Run filtering_first_head_head() first (same contact_threshold / end_threshold) to keep only the files
        whose first interaction starts head-head. In those files interaction_number 1 (= bout_number 1) is
        the first interaction; later head-head bouts of the same files are still in the output.

        1. Contact bouts (any node-node type), same rule as first_interaction:
           - a bout starts on the first frame where any node-node distance is < contact_threshold (mm)
           - it ends on the first frame where every node-node distance is > end_threshold (mm)
           - frames without both larvae, or with a missing node, cannot end a bout
        2. Windows are anchored to the bout, not to the first head-head frame:
           - before: the `window` frames up to the bout start, rel_frame -window..-1 (-1 = last frame before touching)
           - after: the bout end frame + `window` frames, rel_frame 0..window (0 = first frame apart)
           - a side is only extracted if the frame just before its anchor was tracked for both larvae
             (onset_observed / end_observed), i.e. the start / end of the bout was actually seen
        3. Windows are cut short at the neighbouring bout (before_truncated / after_truncated),
           so frames inside or beyond another contact are never included.
           stop_at_next_contact=False: the after window is NOT cut at the next bout. It always runs `window`
           frames from the first frame apart, also when the larvae touch again. Two columns say what was added:
             touching_again   the larvae are touching again on this frame (the frame is inside a later contact bout)
             added_frame      a frame the default leaves out (at or after the start of the next bout).
                              Rows with added_frame == False are exactly the default output.
           The bouts themselves (detection, numbering, their own before windows) are the same either way,
           so a frame after one bout can also be a row of the next bout: always select the bout you want
           (bout_number / interaction_number) before averaging.
        4. Every bout where head-head is the closest pair (< contact_threshold) on at least one frame is kept.
           initial_type / starts_head_head give the closest node pair on the first contact frame:
           filter starts_head_head == True for bouts that began head-head.

        interaction_frame = bout start and no_contact_frame = bout end, so the columns line up with the
        original method. Everything after the event selection (kinematics, alignment, distances) is unchanged.
        Output: head_head_contacts_kinematics_ref-window{window}.csv
        """

        data = []

        parts = ['head', 'body', 'tail']

        def heading_angle(body, head, tail):
            v1 = np.array(body) - np.array(tail)
            v2 = np.array(head) - np.array(body)

            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                return np.nan

            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_theta = np.clip(cos_theta, -1, 1)
            return np.degrees(np.arccos(cos_theta))

        def compute_speed(row_prev, row_curr, part):
            dx = row_curr[f'x_{part}'] - row_prev[f'x_{part}']
            dy = row_curr[f'y_{part}'] - row_prev[f'y_{part}']
            return np.sqrt(dx*dx + dy*dy)

        def compute_heading_angle(row):
            body = (row['x_body'], row['y_body'])
            head = (row['x_head'], row['y_head'])
            tail = (row['x_tail'], row['y_tail'])
            return heading_angle(body, head, tail)

        def compute_approach_angle(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            focal_head = np.array([row_focal['x_head'], row_focal['y_head']], dtype=float)
            other_nodes = np.array([
                [row_other['x_head'], row_other['y_head']],
                [row_other['x_body'], row_other['y_body']],
                [row_other['x_tail'], row_other['y_tail']]
            ], dtype=float)

            head_to_other_nodes = other_nodes - focal_head
            distances = np.linalg.norm(head_to_other_nodes, axis=1)

            if np.isnan(distances).all():
                return np.nan

            closest_vec = head_to_other_nodes[np.nanargmin(distances)]

            if np.isnan(body_head_vec).any() or np.isnan(closest_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            closest_mag = np.linalg.norm(closest_vec)

            if body_head_mag == 0 or closest_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, closest_vec) / (body_head_mag * closest_mag)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        def compute_approach_angle_head(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            head_to_other_head_vec = np.array([
                row_other['x_head'] - row_focal['x_head'],
                row_other['y_head'] - row_focal['y_head']
            ], dtype=float)

            if np.isnan(body_head_vec).any() or np.isnan(head_to_other_head_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            head_to_other_head_mag = np.linalg.norm(head_to_other_head_vec)

            if body_head_mag == 0 or head_to_other_head_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, head_to_other_head_vec) / (
                body_head_mag * head_to_other_head_mag
            )
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        n_bouts_total = 0

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df = df.drop_duplicates(subset=['frame', 'track_id'])
            df_a = df[df['track_id'] == track_ids[0]].set_index('frame').sort_index()
            df_b = df[df['track_id'] == track_ids[1]].set_index('frame').sort_index()

            # frames where both larvae are present
            frames = np.array(sorted(set(df_a.index).intersection(df_b.index)))
            if len(frames) == 0:
                continue

            # ---- all 9 node-node distances per frame (larva a node x larva b node) ----
            nodes_a = np.stack([df_a.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            nodes_b = np.stack([df_b.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)

            dists = np.linalg.norm(nodes_a[:, :, None, :] - nodes_b[:, None, :, :], axis=3).reshape(len(frames), 9)
            measured = np.isfinite(dists)
            dists = np.where(measured, dists, np.inf)
            min_dist = dists.min(axis=1)
            min_idx = dists.argmin(axis=1)

            touching = min_dist < contact_threshold                      # starts a bout
            apart = measured.all(axis=1) & (min_dist > end_threshold)    # ends a bout (every node must be tracked)
            head_head = touching & (min_idx == 0)                        # head-head is the closest pair (index 0 = head x head)

            # ---- 1. contact bouts: (start index, end index), end index = first frame apart ----
            bouts = []
            start_i = None
            for i in range(len(frames)):
                if start_i is None:
                    if touching[i]:
                        start_i = i
                elif apart[i]:
                    bouts.append((start_i, i))
                    start_i = None

            if start_i is not None:
                bouts.append((start_i, None))  # still touching when the tracks end

            # frames that are inside a contact bout (marks touching_again in an after window that runs into a later bout)
            in_bout = np.zeros(len(frames), dtype=bool)
            for bout_start_i, bout_end_i in bouts:
                in_bout[bout_start_i:(bout_end_i if bout_end_i is not None else len(frames))] = True

            n_bouts_total += len(bouts)
            interaction_number = 0

            for bout_i, (start_i, end_i) in enumerate(bouts):

                # ---- 4. keep bouts with a head-head contact, record how the bout started ----
                stop_i = end_i if end_i is not None else len(frames)
                head_head_idx = np.flatnonzero(head_head[start_i:stop_i])
                if len(head_head_idx) == 0:
                    continue

                interaction_number += 1

                onset_frame = frames[start_i]
                end_frame = frames[end_i] if end_i is not None else np.nan
                first_head_head_frame = frames[start_i + head_head_idx[0]]

                node_a = parts[min_idx[start_i] // 3]
                node_b = parts[min_idx[start_i] % 3]
                initial_type = '_'.join(sorted([node_a, node_b]))

                # the frame just before each anchor must be tracked, otherwise the start / end was not seen
                onset_observed = bool(start_i > 0 and frames[start_i - 1] == onset_frame - 1)
                end_observed = bool(end_i is not None and frames[end_i - 1] == end_frame - 1)

                prev_end_i = bouts[bout_i - 1][1] if bout_i > 0 else None
                next_start_i = bouts[bout_i + 1][0] if bout_i + 1 < len(bouts) else None

                frames_since_prev_bout = onset_frame - frames[prev_end_i] if prev_end_i is not None else np.nan
                frames_to_next_bout = (
                    frames[next_start_i] - end_frame
                    if next_start_i is not None and end_i is not None else np.nan
                )

                # ---- 2 + 3. windows anchored to the bout, cut short at the neighbouring bout ----
                before_idx = []
                before_truncated = False
                if onset_observed:
                    lo = int(np.searchsorted(frames, onset_frame - window, side='left'))
                    if prev_end_i is not None and prev_end_i > lo:
                        lo = prev_end_i
                        before_truncated = True
                    before_idx = list(range(lo, start_i))

                after_idx = []
                after_truncated = False
                if end_observed:
                    hi = int(np.searchsorted(frames, end_frame + window, side='right'))
                    # stop_at_next_contact=False: keep the full window, also when the larvae touch again
                    if stop_at_next_contact and next_start_i is not None and next_start_i < hi:
                        hi = next_start_i
                        after_truncated = True
                    after_idx = list(range(end_i, hi))

                # initial head xy from the first frame apart
                if end_observed:
                    start_pos = {
                        track_ids[0]: (df_a.at[end_frame, 'x_head'], df_a.at[end_frame, 'y_head']),
                        track_ids[1]: (df_b.at[end_frame, 'x_head'], df_b.at[end_frame, 'y_head']),
                    }
                else:
                    start_pos = {track_ids[0]: (np.nan, np.nan), track_ids[1]: (np.nan, np.nan)}

                # ---- extract before the bout and from the first frame apart ----
                for i in before_idx + after_idx:
                    f = frames[i]
                    rel_frame = f - onset_frame if i < start_i else f - end_frame

                    row_a = df_a.loc[f]
                    row_b = df_b.loc[f]

                    head_distance = np.sqrt(
                        (row_a['x_head'] - row_b['x_head'])**2 +
                        (row_a['y_head'] - row_b['y_head'])**2
                    )

                    for row, other_row, df_own in ((row_a, row_b, df_a), (row_b, row_a, df_b)):
                        angle = compute_heading_angle(row)
                        approach_angle = compute_approach_angle(row, other_row)
                        approach_angle_head = compute_approach_angle_head(row, other_row)

                        prev = df_own.loc[f - 1] if (f - 1) in df_own.index else None

                        speed_body = compute_speed(prev, row, 'body') if prev is not None else np.nan
                        speed_head = compute_speed(prev, row, 'head') if prev is not None else np.nan
                        speed_tail = compute_speed(prev, row, 'tail') if prev is not None else np.nan
                        previous_angle = compute_heading_angle(prev) if prev is not None else np.nan

                        heading_angle_change = (
                            abs(angle - previous_angle)
                            if not np.isnan(angle) and not np.isnan(previous_angle)
                            else np.nan
                        )

                        x0, y0 = start_pos[row['track_id']]
                        dist_from_start = np.sqrt(
                            (row['x_head'] - x0)**2 +
                            (row['y_head'] - y0)**2
                        )

                        data.append({
                            'file': track_file,
                            'interaction_number': interaction_number,
                            'interaction_frame': onset_frame,      # bout start (first frame touching, any node pair)
                            'no_contact_frame': end_frame,         # bout end (first frame apart)
                            'frame': f,
                            'rel_frame': rel_frame,
                            'rel_time_seconds': rel_frame,
                            'track_id': row['track_id'],
                            'speed_body': speed_body,
                            'speed_head': speed_head,
                            'speed_tail': speed_tail,
                            'heading_angle': angle,
                            'heading_angle_change': heading_angle_change,
                            'approach_angle': approach_angle,
                            'approach_angle_head': approach_angle_head,
                            'min_distance': min_dist[i],
                            'head_distance': head_distance,
                            'dist_from_start': dist_from_start,
                            # coordinates for trajectory plotting
                            'x_head': row['x_head'],
                            'y_head': row['y_head'],
                            'x_body': row['x_body'],
                            'y_body': row['y_body'],
                            'x_tail': row['x_tail'],
                            'y_tail': row['y_tail'],
                            # bout information (new in _2)
                            'bout_number': bout_i + 1,                          # among all contact bouts in the file
                            'initial_type': initial_type,                       # closest node pair on the first contact frame
                            'starts_head_head': initial_type == 'head_head',
                            'first_head_head_frame': first_head_head_frame,
                            'frames_to_first_head_head': first_head_head_frame - onset_frame,
                            'contact_duration_frames': end_frame - onset_frame,
                            'onset_observed': onset_observed,
                            'end_observed': end_observed,
                            'before_truncated': before_truncated,
                            'after_truncated': after_truncated,
                            'frames_since_prev_bout': frames_since_prev_bout,   # frames apart before this bout
                            'frames_to_next_bout': frames_to_next_bout,         # frames apart after this bout
                            'touching_again': bool(in_bout[i]),                 # this frame is inside a later contact bout
                            'added_frame': bool(next_start_i is not None and i >= next_start_i),   # left out when stop_at_next_contact=True
                        })

        result_df = pd.DataFrame(data)

        if not result_df.empty:
            event_cols = ['file', 'interaction_number']
            group_cols = event_cols + ['track_id']
            result_df = result_df.sort_values(group_cols + ['rel_frame']).reset_index(drop=True)

            # ---- directional alignment of the two larvae (body step vectors, as in the original) ----
            steps = result_df[event_cols + ['rel_frame', 'track_id']].copy()
            body_steps = result_df.groupby(group_cols)[['x_body', 'y_body']].diff()
            steps['dx'] = body_steps['x_body']
            steps['dy'] = body_steps['y_body']
            is_track0 = steps['track_id'] == steps.groupby(event_cols)['track_id'].transform('min')

            key = event_cols + ['rel_frame']
            both = steps[is_track0].merge(steps[~is_track0], on=key, suffixes=('_0', '_1'))

            dot = both['dx_0'] * both['dx_1'] + both['dy_0'] * both['dy_1']
            track0_norm = np.hypot(both['dx_0'], both['dy_0'])
            track1_norm = np.hypot(both['dx_1'], both['dy_1'])
            valid = (track0_norm > 0) & (track1_norm > 0)

            both['directional_alignment_cosine'] = (dot / (track0_norm * track1_norm)).where(valid)
            both['track0_projection_onto_track1'] = (dot / track1_norm).where(valid)

            result_df = result_df.merge(
                both[key + ['directional_alignment_cosine', 'track0_projection_onto_track1']],
                on=key,
                how='left'
            )

            # ---- cumulative / straight-line head distances (as in the original) ----
            dx_head = result_df.groupby(group_cols)['x_head'].diff()
            dy_head = result_df.groupby(group_cols)['y_head'].diff()
            result_df['step_distance_head'] = np.sqrt(dx_head**2 + dy_head**2)
            result_df['step_distance_head'] = result_df['step_distance_head'].fillna(0)
            result_df['cum_distance_start'] = result_df.groupby(group_cols)['step_distance_head'].cumsum()

            result_df['cum_distance_0'] = np.nan
            result_df['distance_from_0'] = np.nan
            for _, idx in result_df.groupby(group_cols).groups.items():
                group = result_df.loc[idx].sort_values('rel_frame')

                if not (group['rel_frame'] == 0).any():
                    continue

                zero_idx = group.index[group['rel_frame'] == 0][0]
                zero_x = result_df.at[zero_idx, 'x_head']
                zero_y = result_df.at[zero_idx, 'y_head']

                result_df.at[zero_idx, 'cum_distance_0'] = 0
                result_df.loc[group.index, 'distance_from_0'] = np.sqrt(
                    (group['x_head'] - zero_x)**2 +
                    (group['y_head'] - zero_y)**2
                )

                after = group[group['rel_frame'] >= 0]
                after_steps = after['step_distance_head'].copy()
                after_steps.iloc[0] = 0
                result_df.loc[after.index, 'cum_distance_0'] = after_steps.cumsum()

                before = group[group['rel_frame'] <= 0].sort_values('rel_frame', ascending=False)
                backward_steps = np.sqrt(
                    before['x_head'].diff()**2 + before['y_head'].diff()**2
                ).fillna(0)
                result_df.loc[before.index, 'cum_distance_0'] = backward_steps.cumsum()

            result_df = result_df.drop(columns=['step_distance_head'])

            events = result_df.drop_duplicates(subset=event_cols)
            print(
                f"{len(events)} of {n_bouts_total} contact bouts include a head-head contact, "
                f"{int(events['starts_head_head'].sum())} of them start head-head"
            )
        else:
            print(f"No contact bouts with a head-head contact ({n_bouts_total} contact bouts in total)")

        if not stop_at_next_contact and not result_df.empty:
            print(
                f"After windows not stopped at the next contact: {int(result_df['added_frame'].sum())} rows added, "
                f"{int(result_df['touching_again'].sum())} of them while the larvae are touching again"
            )

        filename = f'head_head_contacts_kinematics_ref-window{window}.csv'
        result_df.to_csv(os.path.join(self.directory, filename), index=False)
        print(f"Saved: {os.path.join(self.directory, filename)}")

        return result_df



    ## EXPLORING INTERACTIONS ##########################################################################################
    ## The same two methods as above (filtering_first_head_head + head_head_contacts_kinematics), for first
    ## interactions that start HEAD-BODY and HEAD-TAIL. Only the contact type and the names differ.
    ## Exploratory: these four methods and their calls under '## EXPLORING INTERACTIONS' in the run block
    ## can be deleted together.



    # METHOD FILTERING_FIRST_HEAD_BODY: KEEPS ONLY THE FILES WHERE THE FIRST INTERACTION STARTS HEAD-BODY
    # first interaction = the first contact bout in the file (any node-node type), found with the same rule as
    # head_body_contacts_kinematics, so the bout tested here is bout 1 there
    # run after digging_mask + conversion (+ filtering_files), before head_body_contacts_kinematics

    def filtering_first_head_body(self, contact_threshold=1, end_threshold=1.5):

        """
        For each file, find the first interaction between the two larvae and keep the file only if that
        interaction starts head-body.
        - the first interaction starts on the first frame where any node-node distance is < contact_threshold (mm)
        - it starts head-body if a head and a body are the closest node pair on that frame
          (either larva's head on the other's body; track_1_node / track_2_node in the csv say whose head)
        - it ends on the first frame where every node-node distance is > end_threshold (mm)
        - files without exactly two track ids are not kept (head_body_contacts_kinematics skips them as well)

        Files that do not pass are removed from track_files / matching_pairs / track_data, as in filtering_files,
        so every method run after this one only sees the files that passed.

        Output: first_head_body_files.csv, one row per file
            passed_filter            Y = the first interaction starts head-body
            outcome                  first_head_body / first_other / no_contact / not_two_larvae
            first_interaction_frame  first contact frame (= interaction_frame of bout 1 in the kinematics csv)
            no_contact_frame         first frame apart (empty if the larvae are still touching when the tracks end)
            initial_type             closest node pair on the first contact frame
            track_1_node, track_2_node   node of the lower / higher track id in that pair
            initial_distance         their distance on that frame (mm)
            onset_observed           the frame just before the first contact was tracked for both larvae.
                                     False = they were already touching when first seen together, so the start
                                     of the contact was not seen (and the kinematics have no before window)
        """

        parts = ['head', 'body', 'tail']

        results = []
        included_track_files = []
        included_matching_pairs = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            result = {
                'file_name': track_file,
                'passed_filter': 'N',
                'outcome': 'no_contact',
                'first_interaction_frame': np.nan,
                'no_contact_frame': np.nan,
                'initial_type': None,
                'track_1_node': None,
                'track_2_node': None,
                'initial_distance': np.nan,
                'onset_observed': None,
            }

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                print(f"{track_file}: {len(track_ids)} track ids, not kept")
                result['outcome'] = 'not_two_larvae'
                results.append(result)
                continue

            df = df.drop_duplicates(subset=['frame', 'track_id'])
            df_a = df[df['track_id'] == track_ids[0]].set_index('frame').sort_index()
            df_b = df[df['track_id'] == track_ids[1]].set_index('frame').sort_index()

            # frames where both larvae are present
            frames = np.array(sorted(set(df_a.index).intersection(df_b.index)))
            if len(frames) == 0:
                results.append(result)
                continue

            # ---- all 9 node-node distances per frame (larva a node x larva b node) ----
            nodes_a = np.stack([df_a.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            nodes_b = np.stack([df_b.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)

            dists = np.linalg.norm(nodes_a[:, :, None, :] - nodes_b[:, None, :, :], axis=3).reshape(len(frames), 9)
            measured = np.isfinite(dists)
            dists = np.where(measured, dists, np.inf)
            min_dist = dists.min(axis=1)
            min_idx = dists.argmin(axis=1)

            touching = min_dist < contact_threshold                      # starts a bout
            apart = measured.all(axis=1) & (min_dist > end_threshold)    # ends a bout (every node must be tracked)

            if not touching.any():
                results.append(result)
                continue

            # ---- the first contact bout: first frame touching -> first later frame apart ----
            start_i = int(np.argmax(touching))
            later_apart = np.flatnonzero(apart[start_i + 1:])
            end_i = start_i + 1 + int(later_apart[0]) if len(later_apart) > 0 else None

            onset_frame = frames[start_i]
            node_a = parts[min_idx[start_i] // 3]
            node_b = parts[min_idx[start_i] % 3]
            initial_type = '_'.join(sorted([node_a, node_b]))
            passed_filter = initial_type == 'body_head'   # initial_type has the two nodes in alphabetical order

            result.update({
                'passed_filter': 'Y' if passed_filter else 'N',
                'outcome': 'first_head_body' if passed_filter else 'first_other',
                'first_interaction_frame': onset_frame,
                'no_contact_frame': frames[end_i] if end_i is not None else np.nan,
                'initial_type': initial_type,
                'track_1_node': node_a,
                'track_2_node': node_b,
                'initial_distance': min_dist[start_i],
                'onset_observed': bool(start_i > 0 and frames[start_i - 1] == onset_frame - 1),
            })
            results.append(result)

            if passed_filter:
                included_track_files.append(track_file)
                included_matching_pairs.append(match)

        first_head_body_files = pd.DataFrame(results)
        if not first_head_body_files.empty:
            for col in ['first_interaction_frame', 'no_contact_frame']:
                first_head_body_files[col] = first_head_body_files[col].astype('Int64')
        first_head_body_files.to_csv(os.path.join(self.directory, 'first_head_body_files.csv'), index=False)

        self.track_files = included_track_files
        self.matching_pairs = included_matching_pairs
        self.track_data = {
            track_file: self.track_data[track_file]
            for track_file in included_track_files
        }

        print(f"Saved first head-body filter to: {os.path.join(self.directory, 'first_head_body_files.csv')}")
        print(f"Included {len(included_track_files)} of {len(results)} files (first interaction starts head-body).")
        if not first_head_body_files.empty:
            print(first_head_body_files['outcome'].value_counts().to_string())
            kept = first_head_body_files[first_head_body_files['passed_filter'] == 'Y']
            n_unseen = int((kept['onset_observed'] == False).sum())
            if n_unseen > 0:
                print(f"{n_unseen} of the included files: the larvae were already touching when first seen together (onset_observed = False)")

        return first_head_body_files




    # METHOD HEAD_BODY_CONTACTS_KINEMATICS: KINEMATICS BEFORE AND AFTER CONTACT BOUTS THAT INCLUDE A HEAD-BODY CONTACT
    # same as head_head_contacts_kinematics, for bouts with a head-body contact
    # run after digging_mask + conversion and after filtering_first_head_body

    def head_body_contacts_kinematics(self, contact_threshold=1, end_threshold=1.5, window=10, stop_at_next_contact=True):

        """
        Same kinematics as head_head_contacts_kinematics: everything below is unchanged, except that a bout is
        kept for a head-body contact (either larva's head on the other's body) and the names say head_body.
        Run filtering_first_head_body() first (same contact_threshold / end_threshold) to keep only the files
        whose first interaction starts head-body. In those files interaction_number 1 (= bout_number 1) is
        the first interaction; later head-body bouts of the same files are still in the output.

        1. Contact bouts (any node-node type), same rule as first_interaction:
           - a bout starts on the first frame where any node-node distance is < contact_threshold (mm)
           - it ends on the first frame where every node-node distance is > end_threshold (mm)
           - frames without both larvae, or with a missing node, cannot end a bout
        2. Windows are anchored to the bout, not to the first head-body frame:
           - before: the `window` frames up to the bout start, rel_frame -window..-1 (-1 = last frame before touching)
           - after: the bout end frame + `window` frames, rel_frame 0..window (0 = first frame apart)
           - a side is only extracted if the frame just before its anchor was tracked for both larvae
             (onset_observed / end_observed), i.e. the start / end of the bout was actually seen
        3. Windows are cut short at the neighbouring bout (before_truncated / after_truncated),
           so frames inside or beyond another contact are never included.
           stop_at_next_contact=False: the after window is NOT cut at the next bout. It always runs `window`
           frames from the first frame apart, also when the larvae touch again. Two columns say what was added:
             touching_again   the larvae are touching again on this frame (the frame is inside a later contact bout)
             added_frame      a frame the default leaves out (at or after the start of the next bout).
                              Rows with added_frame == False are exactly the default output.
           The bouts themselves (detection, numbering, their own before windows) are the same either way,
           so a frame after one bout can also be a row of the next bout: always select the bout you want
           (bout_number / interaction_number) before averaging.
        4. Every bout where head-body is the closest pair (< contact_threshold) on at least one frame is kept.
           initial_type / starts_head_body give the closest node pair on the first contact frame:
           filter starts_head_body == True for bouts that began head-body.
           node_at_start = this larva's node in that closest pair (head = its head was on the other larva).

        interaction_frame = bout start and no_contact_frame = bout end, so the columns line up with the
        original method. Everything after the event selection (kinematics, alignment, distances) is unchanged.
        Output: head_body_contacts_kinematics_ref-window{window}.csv
        """

        data = []

        parts = ['head', 'body', 'tail']

        def heading_angle(body, head, tail):
            v1 = np.array(body) - np.array(tail)
            v2 = np.array(head) - np.array(body)

            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                return np.nan

            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_theta = np.clip(cos_theta, -1, 1)
            return np.degrees(np.arccos(cos_theta))

        def compute_speed(row_prev, row_curr, part):
            dx = row_curr[f'x_{part}'] - row_prev[f'x_{part}']
            dy = row_curr[f'y_{part}'] - row_prev[f'y_{part}']
            return np.sqrt(dx*dx + dy*dy)

        def compute_heading_angle(row):
            body = (row['x_body'], row['y_body'])
            head = (row['x_head'], row['y_head'])
            tail = (row['x_tail'], row['y_tail'])
            return heading_angle(body, head, tail)

        def compute_approach_angle(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            focal_head = np.array([row_focal['x_head'], row_focal['y_head']], dtype=float)
            other_nodes = np.array([
                [row_other['x_head'], row_other['y_head']],
                [row_other['x_body'], row_other['y_body']],
                [row_other['x_tail'], row_other['y_tail']]
            ], dtype=float)

            head_to_other_nodes = other_nodes - focal_head
            distances = np.linalg.norm(head_to_other_nodes, axis=1)

            if np.isnan(distances).all():
                return np.nan

            closest_vec = head_to_other_nodes[np.nanargmin(distances)]

            if np.isnan(body_head_vec).any() or np.isnan(closest_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            closest_mag = np.linalg.norm(closest_vec)

            if body_head_mag == 0 or closest_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, closest_vec) / (body_head_mag * closest_mag)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        def compute_approach_angle_head(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            head_to_other_head_vec = np.array([
                row_other['x_head'] - row_focal['x_head'],
                row_other['y_head'] - row_focal['y_head']
            ], dtype=float)

            if np.isnan(body_head_vec).any() or np.isnan(head_to_other_head_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            head_to_other_head_mag = np.linalg.norm(head_to_other_head_vec)

            if body_head_mag == 0 or head_to_other_head_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, head_to_other_head_vec) / (
                body_head_mag * head_to_other_head_mag
            )
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        n_bouts_total = 0

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df = df.drop_duplicates(subset=['frame', 'track_id'])
            df_a = df[df['track_id'] == track_ids[0]].set_index('frame').sort_index()
            df_b = df[df['track_id'] == track_ids[1]].set_index('frame').sort_index()

            # frames where both larvae are present
            frames = np.array(sorted(set(df_a.index).intersection(df_b.index)))
            if len(frames) == 0:
                continue

            # ---- all 9 node-node distances per frame (larva a node x larva b node) ----
            nodes_a = np.stack([df_a.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            nodes_b = np.stack([df_b.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)

            dists = np.linalg.norm(nodes_a[:, :, None, :] - nodes_b[:, None, :, :], axis=3).reshape(len(frames), 9)
            measured = np.isfinite(dists)
            dists = np.where(measured, dists, np.inf)
            min_dist = dists.min(axis=1)
            min_idx = dists.argmin(axis=1)

            touching = min_dist < contact_threshold                      # starts a bout
            apart = measured.all(axis=1) & (min_dist > end_threshold)    # ends a bout (every node must be tracked)
            head_body = touching & np.isin(min_idx, [1, 3])                # head-body is the closest pair (index 1 = head x body, 3 = body x head)

            # ---- 1. contact bouts: (start index, end index), end index = first frame apart ----
            bouts = []
            start_i = None
            for i in range(len(frames)):
                if start_i is None:
                    if touching[i]:
                        start_i = i
                elif apart[i]:
                    bouts.append((start_i, i))
                    start_i = None

            if start_i is not None:
                bouts.append((start_i, None))  # still touching when the tracks end

            # frames that are inside a contact bout (marks touching_again in an after window that runs into a later bout)
            in_bout = np.zeros(len(frames), dtype=bool)
            for bout_start_i, bout_end_i in bouts:
                in_bout[bout_start_i:(bout_end_i if bout_end_i is not None else len(frames))] = True

            n_bouts_total += len(bouts)
            interaction_number = 0

            for bout_i, (start_i, end_i) in enumerate(bouts):

                # ---- 4. keep bouts with a head-body contact, record how the bout started ----
                stop_i = end_i if end_i is not None else len(frames)
                head_body_idx = np.flatnonzero(head_body[start_i:stop_i])
                if len(head_body_idx) == 0:
                    continue

                interaction_number += 1

                onset_frame = frames[start_i]
                end_frame = frames[end_i] if end_i is not None else np.nan
                first_head_body_frame = frames[start_i + head_body_idx[0]]

                node_a = parts[min_idx[start_i] // 3]
                node_b = parts[min_idx[start_i] % 3]
                initial_type = '_'.join(sorted([node_a, node_b]))

                # the frame just before each anchor must be tracked, otherwise the start / end was not seen
                onset_observed = bool(start_i > 0 and frames[start_i - 1] == onset_frame - 1)
                end_observed = bool(end_i is not None and frames[end_i - 1] == end_frame - 1)

                prev_end_i = bouts[bout_i - 1][1] if bout_i > 0 else None
                next_start_i = bouts[bout_i + 1][0] if bout_i + 1 < len(bouts) else None

                frames_since_prev_bout = onset_frame - frames[prev_end_i] if prev_end_i is not None else np.nan
                frames_to_next_bout = (
                    frames[next_start_i] - end_frame
                    if next_start_i is not None and end_i is not None else np.nan
                )

                # ---- 2 + 3. windows anchored to the bout, cut short at the neighbouring bout ----
                before_idx = []
                before_truncated = False
                if onset_observed:
                    lo = int(np.searchsorted(frames, onset_frame - window, side='left'))
                    if prev_end_i is not None and prev_end_i > lo:
                        lo = prev_end_i
                        before_truncated = True
                    before_idx = list(range(lo, start_i))

                after_idx = []
                after_truncated = False
                if end_observed:
                    hi = int(np.searchsorted(frames, end_frame + window, side='right'))
                    # stop_at_next_contact=False: keep the full window, also when the larvae touch again
                    if stop_at_next_contact and next_start_i is not None and next_start_i < hi:
                        hi = next_start_i
                        after_truncated = True
                    after_idx = list(range(end_i, hi))

                # initial head xy from the first frame apart
                if end_observed:
                    start_pos = {
                        track_ids[0]: (df_a.at[end_frame, 'x_head'], df_a.at[end_frame, 'y_head']),
                        track_ids[1]: (df_b.at[end_frame, 'x_head'], df_b.at[end_frame, 'y_head']),
                    }
                else:
                    start_pos = {track_ids[0]: (np.nan, np.nan), track_ids[1]: (np.nan, np.nan)}

                # ---- extract before the bout and from the first frame apart ----
                for i in before_idx + after_idx:
                    f = frames[i]
                    rel_frame = f - onset_frame if i < start_i else f - end_frame

                    row_a = df_a.loc[f]
                    row_b = df_b.loc[f]

                    head_distance = np.sqrt(
                        (row_a['x_head'] - row_b['x_head'])**2 +
                        (row_a['y_head'] - row_b['y_head'])**2
                    )

                    for row, other_row, df_own in ((row_a, row_b, df_a), (row_b, row_a, df_b)):
                        angle = compute_heading_angle(row)
                        approach_angle = compute_approach_angle(row, other_row)
                        approach_angle_head = compute_approach_angle_head(row, other_row)

                        prev = df_own.loc[f - 1] if (f - 1) in df_own.index else None

                        speed_body = compute_speed(prev, row, 'body') if prev is not None else np.nan
                        speed_head = compute_speed(prev, row, 'head') if prev is not None else np.nan
                        speed_tail = compute_speed(prev, row, 'tail') if prev is not None else np.nan
                        previous_angle = compute_heading_angle(prev) if prev is not None else np.nan

                        heading_angle_change = (
                            abs(angle - previous_angle)
                            if not np.isnan(angle) and not np.isnan(previous_angle)
                            else np.nan
                        )

                        x0, y0 = start_pos[row['track_id']]
                        dist_from_start = np.sqrt(
                            (row['x_head'] - x0)**2 +
                            (row['y_head'] - y0)**2
                        )

                        data.append({
                            'file': track_file,
                            'interaction_number': interaction_number,
                            'interaction_frame': onset_frame,      # bout start (first frame touching, any node pair)
                            'no_contact_frame': end_frame,         # bout end (first frame apart)
                            'frame': f,
                            'rel_frame': rel_frame,
                            'rel_time_seconds': rel_frame,
                            'track_id': row['track_id'],
                            'speed_body': speed_body,
                            'speed_head': speed_head,
                            'speed_tail': speed_tail,
                            'heading_angle': angle,
                            'heading_angle_change': heading_angle_change,
                            'approach_angle': approach_angle,
                            'approach_angle_head': approach_angle_head,
                            'min_distance': min_dist[i],
                            'head_distance': head_distance,
                            'dist_from_start': dist_from_start,
                            # coordinates for trajectory plotting
                            'x_head': row['x_head'],
                            'y_head': row['y_head'],
                            'x_body': row['x_body'],
                            'y_body': row['y_body'],
                            'x_tail': row['x_tail'],
                            'y_tail': row['y_tail'],
                            # bout information (new in _2)
                            'bout_number': bout_i + 1,                          # among all contact bouts in the file
                            'initial_type': initial_type,                       # closest node pair on the first contact frame
                            'starts_head_body': initial_type == 'body_head',
                            'first_head_body_frame': first_head_body_frame,
                            'frames_to_first_head_body': first_head_body_frame - onset_frame,
                            'node_at_start': node_a if row['track_id'] == track_ids[0] else node_b,   # this larva's node in the closest pair on the first contact frame
                            'contact_duration_frames': end_frame - onset_frame,
                            'onset_observed': onset_observed,
                            'end_observed': end_observed,
                            'before_truncated': before_truncated,
                            'after_truncated': after_truncated,
                            'frames_since_prev_bout': frames_since_prev_bout,   # frames apart before this bout
                            'frames_to_next_bout': frames_to_next_bout,         # frames apart after this bout
                            'touching_again': bool(in_bout[i]),                 # this frame is inside a later contact bout
                            'added_frame': bool(next_start_i is not None and i >= next_start_i),   # left out when stop_at_next_contact=True
                        })

        result_df = pd.DataFrame(data)

        if not result_df.empty:
            event_cols = ['file', 'interaction_number']
            group_cols = event_cols + ['track_id']
            result_df = result_df.sort_values(group_cols + ['rel_frame']).reset_index(drop=True)

            # ---- directional alignment of the two larvae (body step vectors, as in the original) ----
            steps = result_df[event_cols + ['rel_frame', 'track_id']].copy()
            body_steps = result_df.groupby(group_cols)[['x_body', 'y_body']].diff()
            steps['dx'] = body_steps['x_body']
            steps['dy'] = body_steps['y_body']
            is_track0 = steps['track_id'] == steps.groupby(event_cols)['track_id'].transform('min')

            key = event_cols + ['rel_frame']
            both = steps[is_track0].merge(steps[~is_track0], on=key, suffixes=('_0', '_1'))

            dot = both['dx_0'] * both['dx_1'] + both['dy_0'] * both['dy_1']
            track0_norm = np.hypot(both['dx_0'], both['dy_0'])
            track1_norm = np.hypot(both['dx_1'], both['dy_1'])
            valid = (track0_norm > 0) & (track1_norm > 0)

            both['directional_alignment_cosine'] = (dot / (track0_norm * track1_norm)).where(valid)
            both['track0_projection_onto_track1'] = (dot / track1_norm).where(valid)

            result_df = result_df.merge(
                both[key + ['directional_alignment_cosine', 'track0_projection_onto_track1']],
                on=key,
                how='left'
            )

            # ---- cumulative / straight-line head distances (as in the original) ----
            dx_head = result_df.groupby(group_cols)['x_head'].diff()
            dy_head = result_df.groupby(group_cols)['y_head'].diff()
            result_df['step_distance_head'] = np.sqrt(dx_head**2 + dy_head**2)
            result_df['step_distance_head'] = result_df['step_distance_head'].fillna(0)
            result_df['cum_distance_start'] = result_df.groupby(group_cols)['step_distance_head'].cumsum()

            result_df['cum_distance_0'] = np.nan
            result_df['distance_from_0'] = np.nan
            for _, idx in result_df.groupby(group_cols).groups.items():
                group = result_df.loc[idx].sort_values('rel_frame')

                if not (group['rel_frame'] == 0).any():
                    continue

                zero_idx = group.index[group['rel_frame'] == 0][0]
                zero_x = result_df.at[zero_idx, 'x_head']
                zero_y = result_df.at[zero_idx, 'y_head']

                result_df.at[zero_idx, 'cum_distance_0'] = 0
                result_df.loc[group.index, 'distance_from_0'] = np.sqrt(
                    (group['x_head'] - zero_x)**2 +
                    (group['y_head'] - zero_y)**2
                )

                after = group[group['rel_frame'] >= 0]
                after_steps = after['step_distance_head'].copy()
                after_steps.iloc[0] = 0
                result_df.loc[after.index, 'cum_distance_0'] = after_steps.cumsum()

                before = group[group['rel_frame'] <= 0].sort_values('rel_frame', ascending=False)
                backward_steps = np.sqrt(
                    before['x_head'].diff()**2 + before['y_head'].diff()**2
                ).fillna(0)
                result_df.loc[before.index, 'cum_distance_0'] = backward_steps.cumsum()

            result_df = result_df.drop(columns=['step_distance_head'])

            events = result_df.drop_duplicates(subset=event_cols)
            print(
                f"{len(events)} of {n_bouts_total} contact bouts include a head-body contact, "
                f"{int(events['starts_head_body'].sum())} of them start head-body"
            )
        else:
            print(f"No contact bouts with a head-body contact ({n_bouts_total} contact bouts in total)")

        if not stop_at_next_contact and not result_df.empty:
            print(
                f"After windows not stopped at the next contact: {int(result_df['added_frame'].sum())} rows added, "
                f"{int(result_df['touching_again'].sum())} of them while the larvae are touching again"
            )

        filename = f'head_body_contacts_kinematics_ref-window{window}.csv'
        result_df.to_csv(os.path.join(self.directory, filename), index=False)
        print(f"Saved: {os.path.join(self.directory, filename)}")

        return result_df



    # METHOD FILTERING_FIRST_HEAD_TAIL: KEEPS ONLY THE FILES WHERE THE FIRST INTERACTION STARTS HEAD-TAIL
    # first interaction = the first contact bout in the file (any node-node type), found with the same rule as
    # head_tail_contacts_kinematics, so the bout tested here is bout 1 there
    # run after digging_mask + conversion (+ filtering_files), before head_tail_contacts_kinematics

    def filtering_first_head_tail(self, contact_threshold=1, end_threshold=1.5):

        """
        For each file, find the first interaction between the two larvae and keep the file only if that
        interaction starts head-tail.
        - the first interaction starts on the first frame where any node-node distance is < contact_threshold (mm)
        - it starts head-tail if a head and a tail are the closest node pair on that frame
          (either larva's head on the other's tail; track_1_node / track_2_node in the csv say whose head)
        - it ends on the first frame where every node-node distance is > end_threshold (mm)
        - files without exactly two track ids are not kept (head_tail_contacts_kinematics skips them as well)

        Files that do not pass are removed from track_files / matching_pairs / track_data, as in filtering_files,
        so every method run after this one only sees the files that passed.

        Output: first_head_tail_files.csv, one row per file
            passed_filter            Y = the first interaction starts head-tail
            outcome                  first_head_tail / first_other / no_contact / not_two_larvae
            first_interaction_frame  first contact frame (= interaction_frame of bout 1 in the kinematics csv)
            no_contact_frame         first frame apart (empty if the larvae are still touching when the tracks end)
            initial_type             closest node pair on the first contact frame
            track_1_node, track_2_node   node of the lower / higher track id in that pair
            initial_distance         their distance on that frame (mm)
            onset_observed           the frame just before the first contact was tracked for both larvae.
                                     False = they were already touching when first seen together, so the start
                                     of the contact was not seen (and the kinematics have no before window)
        """

        parts = ['head', 'body', 'tail']

        results = []
        included_track_files = []
        included_matching_pairs = []

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            result = {
                'file_name': track_file,
                'passed_filter': 'N',
                'outcome': 'no_contact',
                'first_interaction_frame': np.nan,
                'no_contact_frame': np.nan,
                'initial_type': None,
                'track_1_node': None,
                'track_2_node': None,
                'initial_distance': np.nan,
                'onset_observed': None,
            }

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                print(f"{track_file}: {len(track_ids)} track ids, not kept")
                result['outcome'] = 'not_two_larvae'
                results.append(result)
                continue

            df = df.drop_duplicates(subset=['frame', 'track_id'])
            df_a = df[df['track_id'] == track_ids[0]].set_index('frame').sort_index()
            df_b = df[df['track_id'] == track_ids[1]].set_index('frame').sort_index()

            # frames where both larvae are present
            frames = np.array(sorted(set(df_a.index).intersection(df_b.index)))
            if len(frames) == 0:
                results.append(result)
                continue

            # ---- all 9 node-node distances per frame (larva a node x larva b node) ----
            nodes_a = np.stack([df_a.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            nodes_b = np.stack([df_b.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)

            dists = np.linalg.norm(nodes_a[:, :, None, :] - nodes_b[:, None, :, :], axis=3).reshape(len(frames), 9)
            measured = np.isfinite(dists)
            dists = np.where(measured, dists, np.inf)
            min_dist = dists.min(axis=1)
            min_idx = dists.argmin(axis=1)

            touching = min_dist < contact_threshold                      # starts a bout
            apart = measured.all(axis=1) & (min_dist > end_threshold)    # ends a bout (every node must be tracked)

            if not touching.any():
                results.append(result)
                continue

            # ---- the first contact bout: first frame touching -> first later frame apart ----
            start_i = int(np.argmax(touching))
            later_apart = np.flatnonzero(apart[start_i + 1:])
            end_i = start_i + 1 + int(later_apart[0]) if len(later_apart) > 0 else None

            onset_frame = frames[start_i]
            node_a = parts[min_idx[start_i] // 3]
            node_b = parts[min_idx[start_i] % 3]
            initial_type = '_'.join(sorted([node_a, node_b]))
            passed_filter = initial_type == 'head_tail'   # initial_type has the two nodes in alphabetical order

            result.update({
                'passed_filter': 'Y' if passed_filter else 'N',
                'outcome': 'first_head_tail' if passed_filter else 'first_other',
                'first_interaction_frame': onset_frame,
                'no_contact_frame': frames[end_i] if end_i is not None else np.nan,
                'initial_type': initial_type,
                'track_1_node': node_a,
                'track_2_node': node_b,
                'initial_distance': min_dist[start_i],
                'onset_observed': bool(start_i > 0 and frames[start_i - 1] == onset_frame - 1),
            })
            results.append(result)

            if passed_filter:
                included_track_files.append(track_file)
                included_matching_pairs.append(match)

        first_head_tail_files = pd.DataFrame(results)
        if not first_head_tail_files.empty:
            for col in ['first_interaction_frame', 'no_contact_frame']:
                first_head_tail_files[col] = first_head_tail_files[col].astype('Int64')
        first_head_tail_files.to_csv(os.path.join(self.directory, 'first_head_tail_files.csv'), index=False)

        self.track_files = included_track_files
        self.matching_pairs = included_matching_pairs
        self.track_data = {
            track_file: self.track_data[track_file]
            for track_file in included_track_files
        }

        print(f"Saved first head-tail filter to: {os.path.join(self.directory, 'first_head_tail_files.csv')}")
        print(f"Included {len(included_track_files)} of {len(results)} files (first interaction starts head-tail).")
        if not first_head_tail_files.empty:
            print(first_head_tail_files['outcome'].value_counts().to_string())
            kept = first_head_tail_files[first_head_tail_files['passed_filter'] == 'Y']
            n_unseen = int((kept['onset_observed'] == False).sum())
            if n_unseen > 0:
                print(f"{n_unseen} of the included files: the larvae were already touching when first seen together (onset_observed = False)")

        return first_head_tail_files




    # METHOD HEAD_TAIL_CONTACTS_KINEMATICS: KINEMATICS BEFORE AND AFTER CONTACT BOUTS THAT INCLUDE A HEAD-TAIL CONTACT
    # same as head_head_contacts_kinematics, for bouts with a head-tail contact
    # run after digging_mask + conversion and after filtering_first_head_tail

    def head_tail_contacts_kinematics(self, contact_threshold=1, end_threshold=1.5, window=10, stop_at_next_contact=True):

        """
        Same kinematics as head_head_contacts_kinematics: everything below is unchanged, except that a bout is
        kept for a head-tail contact (either larva's head on the other's tail) and the names say head_tail.
        Run filtering_first_head_tail() first (same contact_threshold / end_threshold) to keep only the files
        whose first interaction starts head-tail. In those files interaction_number 1 (= bout_number 1) is
        the first interaction; later head-tail bouts of the same files are still in the output.

        1. Contact bouts (any node-node type), same rule as first_interaction:
           - a bout starts on the first frame where any node-node distance is < contact_threshold (mm)
           - it ends on the first frame where every node-node distance is > end_threshold (mm)
           - frames without both larvae, or with a missing node, cannot end a bout
        2. Windows are anchored to the bout, not to the first head-tail frame:
           - before: the `window` frames up to the bout start, rel_frame -window..-1 (-1 = last frame before touching)
           - after: the bout end frame + `window` frames, rel_frame 0..window (0 = first frame apart)
           - a side is only extracted if the frame just before its anchor was tracked for both larvae
             (onset_observed / end_observed), i.e. the start / end of the bout was actually seen
        3. Windows are cut short at the neighbouring bout (before_truncated / after_truncated),
           so frames inside or beyond another contact are never included.
           stop_at_next_contact=False: the after window is NOT cut at the next bout. It always runs `window`
           frames from the first frame apart, also when the larvae touch again. Two columns say what was added:
             touching_again   the larvae are touching again on this frame (the frame is inside a later contact bout)
             added_frame      a frame the default leaves out (at or after the start of the next bout).
                              Rows with added_frame == False are exactly the default output.
           The bouts themselves (detection, numbering, their own before windows) are the same either way,
           so a frame after one bout can also be a row of the next bout: always select the bout you want
           (bout_number / interaction_number) before averaging.
        4. Every bout where head-tail is the closest pair (< contact_threshold) on at least one frame is kept.
           initial_type / starts_head_tail give the closest node pair on the first contact frame:
           filter starts_head_tail == True for bouts that began head-tail.
           node_at_start = this larva's node in that closest pair (head = its head was on the other larva).

        interaction_frame = bout start and no_contact_frame = bout end, so the columns line up with the
        original method. Everything after the event selection (kinematics, alignment, distances) is unchanged.
        Output: head_tail_contacts_kinematics_ref-window{window}.csv
        """

        data = []

        parts = ['head', 'body', 'tail']

        def heading_angle(body, head, tail):
            v1 = np.array(body) - np.array(tail)
            v2 = np.array(head) - np.array(body)

            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                return np.nan

            cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_theta = np.clip(cos_theta, -1, 1)
            return np.degrees(np.arccos(cos_theta))

        def compute_speed(row_prev, row_curr, part):
            dx = row_curr[f'x_{part}'] - row_prev[f'x_{part}']
            dy = row_curr[f'y_{part}'] - row_prev[f'y_{part}']
            return np.sqrt(dx*dx + dy*dy)

        def compute_heading_angle(row):
            body = (row['x_body'], row['y_body'])
            head = (row['x_head'], row['y_head'])
            tail = (row['x_tail'], row['y_tail'])
            return heading_angle(body, head, tail)

        def compute_approach_angle(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            focal_head = np.array([row_focal['x_head'], row_focal['y_head']], dtype=float)
            other_nodes = np.array([
                [row_other['x_head'], row_other['y_head']],
                [row_other['x_body'], row_other['y_body']],
                [row_other['x_tail'], row_other['y_tail']]
            ], dtype=float)

            head_to_other_nodes = other_nodes - focal_head
            distances = np.linalg.norm(head_to_other_nodes, axis=1)

            if np.isnan(distances).all():
                return np.nan

            closest_vec = head_to_other_nodes[np.nanargmin(distances)]

            if np.isnan(body_head_vec).any() or np.isnan(closest_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            closest_mag = np.linalg.norm(closest_vec)

            if body_head_mag == 0 or closest_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, closest_vec) / (body_head_mag * closest_mag)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        def compute_approach_angle_head(row_focal, row_other):
            body_head_vec = np.array([
                row_focal['x_head'] - row_focal['x_body'],
                row_focal['y_head'] - row_focal['y_body']
            ], dtype=float)

            head_to_other_head_vec = np.array([
                row_other['x_head'] - row_focal['x_head'],
                row_other['y_head'] - row_focal['y_head']
            ], dtype=float)

            if np.isnan(body_head_vec).any() or np.isnan(head_to_other_head_vec).any():
                return np.nan

            body_head_mag = np.linalg.norm(body_head_vec)
            head_to_other_head_mag = np.linalg.norm(head_to_other_head_vec)

            if body_head_mag == 0 or head_to_other_head_mag == 0:
                return np.nan

            cos_theta = np.dot(body_head_vec, head_to_other_head_vec) / (
                body_head_mag * head_to_other_head_mag
            )
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        n_bouts_total = 0

        for match in self.matching_pairs:
            track_file = match['track_file']
            df = self.track_data[track_file]

            track_ids = sorted(df['track_id'].unique())
            if len(track_ids) != 2:
                continue

            df = df.drop_duplicates(subset=['frame', 'track_id'])
            df_a = df[df['track_id'] == track_ids[0]].set_index('frame').sort_index()
            df_b = df[df['track_id'] == track_ids[1]].set_index('frame').sort_index()

            # frames where both larvae are present
            frames = np.array(sorted(set(df_a.index).intersection(df_b.index)))
            if len(frames) == 0:
                continue

            # ---- all 9 node-node distances per frame (larva a node x larva b node) ----
            nodes_a = np.stack([df_a.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)
            nodes_b = np.stack([df_b.loc[frames, [f'x_{p}', f'y_{p}']].to_numpy(dtype=float) for p in parts], axis=1)

            dists = np.linalg.norm(nodes_a[:, :, None, :] - nodes_b[:, None, :, :], axis=3).reshape(len(frames), 9)
            measured = np.isfinite(dists)
            dists = np.where(measured, dists, np.inf)
            min_dist = dists.min(axis=1)
            min_idx = dists.argmin(axis=1)

            touching = min_dist < contact_threshold                      # starts a bout
            apart = measured.all(axis=1) & (min_dist > end_threshold)    # ends a bout (every node must be tracked)
            head_tail = touching & np.isin(min_idx, [2, 6])                # head-tail is the closest pair (index 2 = head x tail, 6 = tail x head)

            # ---- 1. contact bouts: (start index, end index), end index = first frame apart ----
            bouts = []
            start_i = None
            for i in range(len(frames)):
                if start_i is None:
                    if touching[i]:
                        start_i = i
                elif apart[i]:
                    bouts.append((start_i, i))
                    start_i = None

            if start_i is not None:
                bouts.append((start_i, None))  # still touching when the tracks end

            # frames that are inside a contact bout (marks touching_again in an after window that runs into a later bout)
            in_bout = np.zeros(len(frames), dtype=bool)
            for bout_start_i, bout_end_i in bouts:
                in_bout[bout_start_i:(bout_end_i if bout_end_i is not None else len(frames))] = True

            n_bouts_total += len(bouts)
            interaction_number = 0

            for bout_i, (start_i, end_i) in enumerate(bouts):

                # ---- 4. keep bouts with a head-tail contact, record how the bout started ----
                stop_i = end_i if end_i is not None else len(frames)
                head_tail_idx = np.flatnonzero(head_tail[start_i:stop_i])
                if len(head_tail_idx) == 0:
                    continue

                interaction_number += 1

                onset_frame = frames[start_i]
                end_frame = frames[end_i] if end_i is not None else np.nan
                first_head_tail_frame = frames[start_i + head_tail_idx[0]]

                node_a = parts[min_idx[start_i] // 3]
                node_b = parts[min_idx[start_i] % 3]
                initial_type = '_'.join(sorted([node_a, node_b]))

                # the frame just before each anchor must be tracked, otherwise the start / end was not seen
                onset_observed = bool(start_i > 0 and frames[start_i - 1] == onset_frame - 1)
                end_observed = bool(end_i is not None and frames[end_i - 1] == end_frame - 1)

                prev_end_i = bouts[bout_i - 1][1] if bout_i > 0 else None
                next_start_i = bouts[bout_i + 1][0] if bout_i + 1 < len(bouts) else None

                frames_since_prev_bout = onset_frame - frames[prev_end_i] if prev_end_i is not None else np.nan
                frames_to_next_bout = (
                    frames[next_start_i] - end_frame
                    if next_start_i is not None and end_i is not None else np.nan
                )

                # ---- 2 + 3. windows anchored to the bout, cut short at the neighbouring bout ----
                before_idx = []
                before_truncated = False
                if onset_observed:
                    lo = int(np.searchsorted(frames, onset_frame - window, side='left'))
                    if prev_end_i is not None and prev_end_i > lo:
                        lo = prev_end_i
                        before_truncated = True
                    before_idx = list(range(lo, start_i))

                after_idx = []
                after_truncated = False
                if end_observed:
                    hi = int(np.searchsorted(frames, end_frame + window, side='right'))
                    # stop_at_next_contact=False: keep the full window, also when the larvae touch again
                    if stop_at_next_contact and next_start_i is not None and next_start_i < hi:
                        hi = next_start_i
                        after_truncated = True
                    after_idx = list(range(end_i, hi))

                # initial head xy from the first frame apart
                if end_observed:
                    start_pos = {
                        track_ids[0]: (df_a.at[end_frame, 'x_head'], df_a.at[end_frame, 'y_head']),
                        track_ids[1]: (df_b.at[end_frame, 'x_head'], df_b.at[end_frame, 'y_head']),
                    }
                else:
                    start_pos = {track_ids[0]: (np.nan, np.nan), track_ids[1]: (np.nan, np.nan)}

                # ---- extract before the bout and from the first frame apart ----
                for i in before_idx + after_idx:
                    f = frames[i]
                    rel_frame = f - onset_frame if i < start_i else f - end_frame

                    row_a = df_a.loc[f]
                    row_b = df_b.loc[f]

                    head_distance = np.sqrt(
                        (row_a['x_head'] - row_b['x_head'])**2 +
                        (row_a['y_head'] - row_b['y_head'])**2
                    )

                    for row, other_row, df_own in ((row_a, row_b, df_a), (row_b, row_a, df_b)):
                        angle = compute_heading_angle(row)
                        approach_angle = compute_approach_angle(row, other_row)
                        approach_angle_head = compute_approach_angle_head(row, other_row)

                        prev = df_own.loc[f - 1] if (f - 1) in df_own.index else None

                        speed_body = compute_speed(prev, row, 'body') if prev is not None else np.nan
                        speed_head = compute_speed(prev, row, 'head') if prev is not None else np.nan
                        speed_tail = compute_speed(prev, row, 'tail') if prev is not None else np.nan
                        previous_angle = compute_heading_angle(prev) if prev is not None else np.nan

                        heading_angle_change = (
                            abs(angle - previous_angle)
                            if not np.isnan(angle) and not np.isnan(previous_angle)
                            else np.nan
                        )

                        x0, y0 = start_pos[row['track_id']]
                        dist_from_start = np.sqrt(
                            (row['x_head'] - x0)**2 +
                            (row['y_head'] - y0)**2
                        )

                        data.append({
                            'file': track_file,
                            'interaction_number': interaction_number,
                            'interaction_frame': onset_frame,      # bout start (first frame touching, any node pair)
                            'no_contact_frame': end_frame,         # bout end (first frame apart)
                            'frame': f,
                            'rel_frame': rel_frame,
                            'rel_time_seconds': rel_frame,
                            'track_id': row['track_id'],
                            'speed_body': speed_body,
                            'speed_head': speed_head,
                            'speed_tail': speed_tail,
                            'heading_angle': angle,
                            'heading_angle_change': heading_angle_change,
                            'approach_angle': approach_angle,
                            'approach_angle_head': approach_angle_head,
                            'min_distance': min_dist[i],
                            'head_distance': head_distance,
                            'dist_from_start': dist_from_start,
                            # coordinates for trajectory plotting
                            'x_head': row['x_head'],
                            'y_head': row['y_head'],
                            'x_body': row['x_body'],
                            'y_body': row['y_body'],
                            'x_tail': row['x_tail'],
                            'y_tail': row['y_tail'],
                            # bout information (new in _2)
                            'bout_number': bout_i + 1,                          # among all contact bouts in the file
                            'initial_type': initial_type,                       # closest node pair on the first contact frame
                            'starts_head_tail': initial_type == 'head_tail',
                            'first_head_tail_frame': first_head_tail_frame,
                            'frames_to_first_head_tail': first_head_tail_frame - onset_frame,
                            'node_at_start': node_a if row['track_id'] == track_ids[0] else node_b,   # this larva's node in the closest pair on the first contact frame
                            'contact_duration_frames': end_frame - onset_frame,
                            'onset_observed': onset_observed,
                            'end_observed': end_observed,
                            'before_truncated': before_truncated,
                            'after_truncated': after_truncated,
                            'frames_since_prev_bout': frames_since_prev_bout,   # frames apart before this bout
                            'frames_to_next_bout': frames_to_next_bout,         # frames apart after this bout
                            'touching_again': bool(in_bout[i]),                 # this frame is inside a later contact bout
                            'added_frame': bool(next_start_i is not None and i >= next_start_i),   # left out when stop_at_next_contact=True
                        })

        result_df = pd.DataFrame(data)

        if not result_df.empty:
            event_cols = ['file', 'interaction_number']
            group_cols = event_cols + ['track_id']
            result_df = result_df.sort_values(group_cols + ['rel_frame']).reset_index(drop=True)

            # ---- directional alignment of the two larvae (body step vectors, as in the original) ----
            steps = result_df[event_cols + ['rel_frame', 'track_id']].copy()
            body_steps = result_df.groupby(group_cols)[['x_body', 'y_body']].diff()
            steps['dx'] = body_steps['x_body']
            steps['dy'] = body_steps['y_body']
            is_track0 = steps['track_id'] == steps.groupby(event_cols)['track_id'].transform('min')

            key = event_cols + ['rel_frame']
            both = steps[is_track0].merge(steps[~is_track0], on=key, suffixes=('_0', '_1'))

            dot = both['dx_0'] * both['dx_1'] + both['dy_0'] * both['dy_1']
            track0_norm = np.hypot(both['dx_0'], both['dy_0'])
            track1_norm = np.hypot(both['dx_1'], both['dy_1'])
            valid = (track0_norm > 0) & (track1_norm > 0)

            both['directional_alignment_cosine'] = (dot / (track0_norm * track1_norm)).where(valid)
            both['track0_projection_onto_track1'] = (dot / track1_norm).where(valid)

            result_df = result_df.merge(
                both[key + ['directional_alignment_cosine', 'track0_projection_onto_track1']],
                on=key,
                how='left'
            )

            # ---- cumulative / straight-line head distances (as in the original) ----
            dx_head = result_df.groupby(group_cols)['x_head'].diff()
            dy_head = result_df.groupby(group_cols)['y_head'].diff()
            result_df['step_distance_head'] = np.sqrt(dx_head**2 + dy_head**2)
            result_df['step_distance_head'] = result_df['step_distance_head'].fillna(0)
            result_df['cum_distance_start'] = result_df.groupby(group_cols)['step_distance_head'].cumsum()

            result_df['cum_distance_0'] = np.nan
            result_df['distance_from_0'] = np.nan
            for _, idx in result_df.groupby(group_cols).groups.items():
                group = result_df.loc[idx].sort_values('rel_frame')

                if not (group['rel_frame'] == 0).any():
                    continue

                zero_idx = group.index[group['rel_frame'] == 0][0]
                zero_x = result_df.at[zero_idx, 'x_head']
                zero_y = result_df.at[zero_idx, 'y_head']

                result_df.at[zero_idx, 'cum_distance_0'] = 0
                result_df.loc[group.index, 'distance_from_0'] = np.sqrt(
                    (group['x_head'] - zero_x)**2 +
                    (group['y_head'] - zero_y)**2
                )

                after = group[group['rel_frame'] >= 0]
                after_steps = after['step_distance_head'].copy()
                after_steps.iloc[0] = 0
                result_df.loc[after.index, 'cum_distance_0'] = after_steps.cumsum()

                before = group[group['rel_frame'] <= 0].sort_values('rel_frame', ascending=False)
                backward_steps = np.sqrt(
                    before['x_head'].diff()**2 + before['y_head'].diff()**2
                ).fillna(0)
                result_df.loc[before.index, 'cum_distance_0'] = backward_steps.cumsum()

            result_df = result_df.drop(columns=['step_distance_head'])

            events = result_df.drop_duplicates(subset=event_cols)
            print(
                f"{len(events)} of {n_bouts_total} contact bouts include a head-tail contact, "
                f"{int(events['starts_head_tail'].sum())} of them start head-tail"
            )
        else:
            print(f"No contact bouts with a head-tail contact ({n_bouts_total} contact bouts in total)")

        if not stop_at_next_contact and not result_df.empty:
            print(
                f"After windows not stopped at the next contact: {int(result_df['added_frame'].sum())} rows added, "
                f"{int(result_df['touching_again'].sum())} of them while the larvae are touching again"
            )

        filename = f'head_tail_contacts_kinematics_ref-window{window}.csv'
        result_df.to_csv(os.path.join(self.directory, filename), index=False)
        print(f"Saved: {os.path.join(self.directory, filename)}")

        return result_df

    ## END OF EXPLORING INTERACTIONS ###################################################################################




    def interaction_type_bout(self, continue_threshold=1.5, save=True):

        # continue_threshold: once started, a bout can CONTINUE while min_dist < this (default 1.5 mm)
        # save=False returns the bouts without writing interaction_type_bout.csv
        threshold = 1.0           # must hit this to START a bout

        def unify_interaction_type(part1, part2):
            return '_'.join(sorted([part1, part2]))

        body_parts = ['head', 'body', 'tail']
        interaction_pairs = list(itertools.product(body_parts, body_parts))

        unified_types = [
            'head_head', 'tail_tail', 'body_body',
            'body_head', 'body_tail', 'head_tail'
        ]

        bouts = []

        for track_file in self.track_files:
            df = self.track_data[track_file].copy()
            df.sort_values(by='frame', inplace=True)

            active_bouts = {}  # key: (id1, id2) -> bout dict
            bout_counter = 0

            for frame in df['frame'].unique():
                frame_data = df[df['frame'] == frame]
                track_ids = frame_data['track_id'].unique()

                # Build coordinate lookups for each part
                coords = {
                    part: {
                        row['track_id']: np.array([row[f'x_{part}'], row[f'y_{part}']])
                        for _, row in frame_data.iterrows()
                    }
                    for part in body_parts
                }

                # pairs with any <1mm contacts this frame (used to START bouts + log real interactions)
                interacting_pairs = {}  # pair_key -> list of interaction types (<1mm)

                # pairs with min distance <1.5mm this frame (used to CONTINUE bouts)
                close_pairs = {}        # pair_key -> closest_type (min-distance type)

                for id1, id2 in itertools.combinations(track_ids, 2):

                    interactions = []
                    min_dist = float('inf')
                    closest_type = None

                    for part1, part2 in interaction_pairs:
                        coord1 = coords[part1].get(id1)
                        coord2 = coords[part2].get(id2)
                        if coord1 is None or coord2 is None:
                            continue

                        dist = np.linalg.norm(coord1 - coord2)

                        # track minimum distance + its type
                        if dist < min_dist:
                            min_dist = dist
                            closest_type = unify_interaction_type(part1, part2)

                        # record all true contact types (<1mm)
                        if dist < threshold:
                            interactions.append(unify_interaction_type(part1, part2))

                    pair_key = tuple(sorted((id1, id2)))

                    # continuation condition: within 1.5mm
                    if closest_type is not None and min_dist < continue_threshold:
                        close_pairs[pair_key] = closest_type

                    # start/true-contact condition: any <1mm
                    if interactions:
                        interacting_pairs[pair_key] = interactions

                current_close = set(close_pairs.keys())

                # 1) END bouts that are no longer within 1.5mm
                for pair in list(active_bouts.keys()):
                    if pair not in current_close:
                        bout = active_bouts.pop(pair)
                        interactions_all = bout['interactions']
                        if interactions_all:
                            type_counts = Counter(interactions_all)
                            bout_data = {
                                'file': track_file,
                                'bout_id': bout['bout_id'],
                                'track_1': pair[0],
                                'track_2': pair[1],
                                'start_frame': bout['start_frame'],
                                'end_frame': bout['end_frame'],
                                'duration': bout['end_frame'] - bout['start_frame'] + 1,
                                'initial_type': bout['initial_type'],
                                'predominant_type': Counter(interactions_all).most_common(1)[0][0],
                            }
                            for t in unified_types:
                                bout_data[t] = type_counts.get(t, 0)
                            bouts.append(bout_data)

                # 2) UPDATE existing bouts that are still within 1.5mm
                for pair in list(active_bouts.keys()):
                    # (pair must be in close_pairs here)
                    active_bouts[pair]['end_frame'] = frame

                    if pair in interacting_pairs:
                        # real interactions (<1mm)
                        active_bouts[pair]['interactions'].extend(interacting_pairs[pair])
                    else:
                        # between 1.0 and 1.5mm: filler closest type
                        active_bouts[pair]['interactions'].append(close_pairs[pair])


                # 3) START new bouts ONLY if they hit <1mm this frame
                for pair, interactions in interacting_pairs.items():
                    if pair in active_bouts:
                        continue
                    active_bouts[pair] = {
                        'bout_id': bout_counter,
                        'start_frame': frame,
                        'end_frame': frame,
                        'initial_type': close_pairs[pair],  # closest node pair on the bout's first frame
                        'interactions': interactions.copy(),
                    }
                    bout_counter += 1

            # Finalize remaining bouts at end of file
            for pair, bout in active_bouts.items():
                interactions_all = bout['interactions']
                if interactions_all:
                    type_counts = Counter(interactions_all)
                    bout_data = {
                        'file': track_file,
                        'bout_id': bout['bout_id'],
                        'track_1': pair[0],
                        'track_2': pair[1],
                        'start_frame': bout['start_frame'],
                        'end_frame': bout['end_frame'],
                        'duration': bout['end_frame'] - bout['start_frame'] + 1,
                        'initial_type': bout['initial_type'],
                        'predominant_type': Counter(interactions_all).most_common(1)[0][0],
                    }
                    for t in unified_types:
                        bout_data[t] = type_counts.get(t, 0)
                    bouts.append(bout_data)

        bout_df = pd.DataFrame(bouts).sort_values(by=['file', 'bout_id'])
        if save:
            bout_df.to_csv(os.path.join(self.directory, "interaction_type_bout.csv"), index=False)
        return bout_df
    


    # METHOD PROBABILITY_OF_CONTACT: WHEN A PAIR OF LARVAE COMES WITHIN 5 MM, DO THEY TOUCH?

    def probability_of_contact(self, encounter_threshold=5.0, contact_threshold=1.0):

        """
        Probability that a close encounter turns into contact, per PAIR of larvae.

        An encounter OPENS on the first frame where any node (head/body/tail) of one larva is within
        encounter_threshold mm (<=) of any node of the other - the same 'within 5 mm' as filtering_files -
        and CLOSES once the pair has been further apart than that for EXIT_FRAMES consecutive frames.
        It is scored 'contacted' if any node-node distance reaches contact_threshold mm (<=, the same
        touching test as filtering_files) at any point while it is open.

        One row per encounter of a pair, so each meeting is counted once (not once per larva).

        Run BEFORE filtering_files(): videos where the larvae came within 5 mm but never touched have to
        stay in, otherwise P(contact) is overestimated - most in the conditions that touch least.

        Facing at the start of each encounter, for each larva: angle between its body->head vector and
        the direction from its head to the other larva's body (0 deg = pointing straight at it).
        facing_at_start = at least one of the two larvae points at the other (< ANGLE_THRESHOLD).

        'end_reason':
            exit         - the pair separated again (a complete encounter)
            gap          - tracking gap longer than MAX_FRAME_GAP (digging_mask() removes digging rows,
                           so a larva starting to dig mid-encounter also ends up here)
            end_of_file  - still together when the recording ended
        'starts_at_video_start' = the pair was already within range on the first frame with both larvae,
        so it is not a real approach (usually dropped at analysis time).

        Distances are in mm once conversion() has been run.
        """

        EXIT_FRAMES = 2            # consecutive frames apart before an encounter closes
        ANGLE_THRESHOLD = 35.0     # degrees, a larva counts as facing the other
        MAX_FRAME_GAP = 2          # frames, a larger tracking gap ends the encounter

        parts = ['head', 'body', 'tail']
        encounters = []

        for track_file in self.track_files:

            df = self.track_data[track_file]
            df = df.dropna(subset=['frame', 'track_id'])
            df = df.drop_duplicates(subset=['frame', 'track_id'])

            tracks = np.sort(df['track_id'].unique())
            if len(tracks) < 2:
                print(f"Fewer than two larvae in {track_file}, skipping")
                continue

            # (n_frames x n_tracks) grid of every node coordinate
            X, Y = {}, {}
            for part in parts:
                X[part] = df.pivot(index='frame', columns='track_id', values=f'x_{part}').reindex(columns=tracks)
                Y[part] = df.pivot(index='frame', columns='track_id', values=f'y_{part}').reindex(columns=tracks)

            all_frames = X['head'].index.to_numpy()
            X = {p: v.to_numpy(float) for p, v in X.items()}
            Y = {p: v.to_numpy(float) for p, v in Y.items()}

            for i, j in combinations(range(len(tracks)), 2):

                # the nine node-node distances between the two larvae
                D = np.vstack([
                    np.hypot(X[p_1][:, i] - X[p_2][:, j], Y[p_1][:, i] - Y[p_2][:, j])
                    for p_1 in parts for p_2 in parts
                ])

                # frames where both larvae are tracked
                keep = ~np.isnan(D).all(axis=0)
                if not keep.any():
                    continue

                D = D[:, keep]
                frame = all_frames[keep]

                # closest node-node distance of the pair on each frame
                node = np.min(np.where(np.isnan(D), np.inf, D), axis=0)

                def facing_angle(a, b):
                    # larva a: body->head vs head->(larva b's body), in degrees
                    v1_x = (X['head'][:, a] - X['body'][:, a])[keep]
                    v1_y = (Y['head'][:, a] - Y['body'][:, a])[keep]
                    v2_x = (X['body'][:, b] - X['head'][:, a])[keep]
                    v2_y = (Y['body'][:, b] - Y['head'][:, a])[keep]
                    dot = v1_x * v2_x + v1_y * v2_y
                    mag = np.hypot(v1_x, v1_y) * np.hypot(v2_x, v2_y)
                    with np.errstate(invalid='ignore', divide='ignore'):
                        cos = np.clip(np.where(mag > 0, dot / mag, np.nan), -1, 1)
                    return np.degrees(np.arccos(cos))

                angle_1 = facing_angle(i, j)
                angle_2 = facing_angle(j, i)

                inside = node <= encounter_threshold

                def summarise(a_k, b_k, end_reason):

                    n = node[a_k:b_k + 1]
                    contact = np.where(n <= contact_threshold)[0]
                    a1, a2 = angle_1[a_k], angle_2[a_k]
                    facing_1, facing_2 = bool(a1 < ANGLE_THRESHOLD), bool(a2 < ANGLE_THRESHOLD)   # NaN -> False

                    return {
                        'file': track_file,
                        'track_1': tracks[i],
                        'track_2': tracks[j],
                        'start_frame': frame[a_k],
                        'end_frame': frame[b_k],
                        'duration': frame[b_k] - frame[a_k] + 1,
                        'n_frames': b_k - a_k + 1,
                        'min_node_dist': n.min(),
                        'contacted': len(contact) > 0,
                        'contact_frame': frame[a_k + contact[0]] if len(contact) else np.nan,
                        'latency': frame[a_k + contact[0]] - frame[a_k] if len(contact) else np.nan,
                        'angle_1_at_start': a1,
                        'angle_2_at_start': a2,
                        'n_facing_at_start': int(facing_1) + int(facing_2),
                        'facing_at_start': facing_1 or facing_2,
                        'starts_at_video_start': a_k == 0,
                        'end_reason': end_reason,
                    }

                open_bout = False
                start_k = None
                last_inside_k = None
                outside_run = 0

                for k in range(len(frame)):

                    gap = frame[k] - frame[k - 1] if k > 0 else 0

                    # a tracking gap breaks an open encounter
                    if open_bout and gap > MAX_FRAME_GAP:
                        encounters.append(summarise(start_k, last_inside_k, 'gap'))
                        open_bout = False
                        outside_run = 0

                    # closed: a new encounter opens on the next frame the pair is within range
                    if not open_bout:
                        if inside[k]:
                            open_bout = True
                            start_k = k
                            last_inside_k = k
                            outside_run = 0
                        continue

                    if inside[k]:
                        last_inside_k = k
                        outside_run = 0
                    else:
                        outside_run += 1
                        if outside_run >= EXIT_FRAMES:
                            encounters.append(summarise(start_k, last_inside_k, 'exit'))
                            open_bout = False
                            outside_run = 0

                if open_bout:
                    encounters.append(summarise(start_k, last_inside_k, 'end_of_file'))

        df = pd.DataFrame(encounters)

        if self.use_shorten and self.shorten_duration is not None:
            suffix = f"_{self.shorten_duration}"
        else:
            suffix = ""

        filename = f"probability_of_contact{suffix}.csv"
        df.to_csv(os.path.join(self.directory, filename), index=False)

        # per-video table: one row for EVERY video in the directory, including videos where the larvae never
        # came within encounter_threshold (those have no rows in the encounter file above), so the fraction of
        # videos that contacted can be taken over ALL videos
        per_video = []
        for track_file in self.track_files:
            tracked = self.track_data[track_file].dropna(subset=['frame', 'track_id'])
            n_tracks = tracked['track_id'].nunique()
            file_encounters = df[df['file'] == track_file] if len(df) else pd.DataFrame()
            has_encounters = len(file_encounters) > 0
            contact_frames = file_encounters['contact_frame'].dropna() if has_encounters else pd.Series(dtype=float)

            per_video.append({
                'file': track_file,
                'n_tracks': n_tracks,
                'two_larvae_tracked': n_tracks >= 2,   # False = video skipped above (fewer than two larvae)
                'last_frame': tracked['frame'].max() if len(tracked) else np.nan,
                'n_encounters': len(file_encounters),
                'n_encounters_contacted': int(file_encounters['contacted'].sum()) if has_encounters else 0,
                'contacted': len(contact_frames) > 0,
                'first_encounter_frame': file_encounters['start_frame'].min() if has_encounters else np.nan,
                'first_contact_frame': contact_frames.min() if len(contact_frames) else np.nan,
            })

        per_video_df = pd.DataFrame(per_video)
        per_video_filename = f"probability_of_contact_per_video{suffix}.csv"
        per_video_df.to_csv(os.path.join(self.directory, per_video_filename), index=False)
        if len(per_video_df):
            two = per_video_df[per_video_df['two_larvae_tracked']]
            print(f"\nPer-video table saved ({per_video_filename}): {len(per_video_df)} videos, "
                  f"{int(two['contacted'].sum())} of {len(two)} videos with two larvae contacted")

        # summary: complete encounters that are real approaches, P(contact) averaged per video
        if len(df):
            complete = df[(df['end_reason'] == 'exit') & ~df['starts_at_video_start']]
            per_video = complete.groupby('file')['contacted'].mean()
            print(f"\n{len(df)} encounters ({len(complete)} complete) within {encounter_threshold} mm "
                  f"in {df['file'].nunique()} of {len(self.track_files)} videos")
            if len(complete):
                print(f"  P(contact | within {encounter_threshold} mm), mean per video = {per_video.mean():.3f}  "
                      f"(n = {len(per_video)} videos)")
        else:
            print("No encounters detected")

        return df



    # METHOD HEAD_INTERACTION: INTERACTION BOUTS THAT START WITH HEAD-HEAD CONTACT
    # the bouts ARE interaction_type_bout()'s bouts (nothing is detected again here); a bout is kept if its first
    # contact is head-head, then read frame by frame: the contact-type sequence inside it, and both larvae's
    # speed + the min node-node distance from `window` s before it starts to `window` s after it ends

    def head_interaction(self, bouts=None, window=30, fps=1):

        """
        Bouts are exactly those of interaction_type_bout(): a bout starts on a frame where any node-node
        distance is < 1 mm, continues while the closest node-node distance is < 1.5 mm, frames where neither
        larva has a row are skipped, and a frame where only one larva has a row ends it.
        bouts = the DataFrame interaction_type_bout() returned for the same track data; None runs it here
        (which also saves interaction_type_bout.csv, as usual).

        Kept: initial_type == 'head_head', i.e. a head-head distance < 1 mm on the bout's first frame.
        hh_closest_at_start = head-head is also the CLOSEST node pair on that frame (False: another pair,
        e.g. head-body, was closer). Strict 'starts head-head' = hh_closest_at_start == True.

        Contact type of each frame inside a bout = the closest node pair (as 'Closest Interaction Type' /
        touch_type elsewhere in this script), on < 1 mm frames and on 1-1.5 mm continuation frames alike.

        head_interaction_bouts.csv - one row per kept bout
            file, video, housing, condition, bout_id, track_1, track_2
            start_frame, end_frame, start_s, end_s
            duration (frames, end - start + 1, as interaction_type_bout), duration_s, n_frames_observed
            start_reason   approach       - both larvae tracked on the previous frame with rows, not touching
                           larva_appeared - one of them had no row on that frame (back from digging / re-detected)
                           video_start    - first frame of the data
            end_reason     separated      - next frame with rows: both larvae there, closest node-node >= 1.5 mm
                           larva_missing  - next frame with rows: one of them has no row (digging / left) -> censored
                           video_end      - the data end during the bout -> censored
            bout_number_pair        1 = first bout (any contact type) of this pair in the video
            bout_number_track_1/_2  1 = first bout (any contact type, any partner) of that larva
            hh_bout_number_pair     1 = first head-head-start bout of this pair
            prev_bout_gap_s, next_bout_gap_s  s from the pair's previous bout end to this start / this end to the next start
            next_bout_initial_type            initial_type of the pair's next bout (any type)
            hh_closest_at_start
            sequence       closest node pair frame by frame, repeats merged, e.g. 'head_head>body_head>head_tail'
            sequence_s     s in each step of sequence, e.g. '3;2;5' (frames where neither larva has a row not counted)
            n_steps
            hh_phase_s     length of the first step if it is head_head (the initial head-head phase), else 0
            next_type      contact type after the initial head-head phase ('none' = the bout ends in head-head)
            track_1_node_next, track_2_node_next   each larva's node in that next contact (head / body / tail)
            time_<type>_s  s with each closest node pair
            initial_type, predominant_type, head_head ... head_tail   copied from interaction_type_bout
            types_match    the frame-by-frame types reproduce interaction_type_bout's type counts (should all be True)

        head_interaction_kinematics_window{window}.csv - one row per kept bout x larva x frame,
        start_frame - window to end_frame + window (inside the data)
            file, video, housing, condition, bout_id, track_id, partner_id, frame, time_s
            phase          pre (before start_frame) / during / post (after end_frame)
            rel_start, rel_end    frame - start_frame, frame - end_frame
            own_present, both_present
            in_other_bout  frame is inside another bout of the same pair (any contact type)
            speed          body displacement from the previous frame x fps (mm/s), consecutive frames only,
                           as in post_first_interaction
            min_dist       closest node-node distance between the two larvae (mm), as in post_first_interaction
            contact        min_dist < 1 mm
            closest_type, own_node, partner_node   closest node pair; this larva's node and the partner's node in it
            x_/y_ head, body, tail                 this larva's node coordinates (mm)

        Run after digging_mask() + conversion() (+ filtering_files(), as for interaction_type_bout).
        fps = frames per second (1 for these videos): frames -> s and mm/frame -> mm/s.
        """

        threshold = 1.0           # as interaction_type_bout: start / true contact
        continue_threshold = 1.5  # as interaction_type_bout: continuation

        parts = ['head', 'body', 'tail']
        node_pairs = list(itertools.product(parts, parts))          # (track_1 node, track_2 node)
        pair_types = ['_'.join(sorted(p)) for p in node_pairs]     # as unify_interaction_type
        unified_types = ['head_head', 'tail_tail', 'body_body', 'body_head', 'body_tail', 'head_tail']
        cols = [f'{c}_{p}' for p in parts for c in ('x', 'y')]

        condition = os.path.basename(os.path.normpath(self.directory))
        housing = os.path.basename(os.path.dirname(os.path.normpath(self.directory)))

        if bouts is None:
            bouts = self.interaction_type_bout()

        # ---- numbering and gaps over ALL bouts (any contact type) ----
        bouts = bouts.dropna(subset=['initial_type'])
        bouts = bouts.sort_values(['file', 'start_frame', 'bout_id']).reset_index(drop=True)
        pair_key = ['file', 'track_1', 'track_2']
        by_pair = bouts.groupby(pair_key)
        bouts['bout_number_pair'] = by_pair.cumcount() + 1
        bouts['prev_bout_gap_s'] = (bouts['start_frame'] - by_pair['end_frame'].shift(1)) / fps
        bouts['next_bout_gap_s'] = (by_pair['start_frame'].shift(-1) - bouts['end_frame']) / fps
        bouts['next_bout_initial_type'] = by_pair['initial_type'].shift(-1)

        larva_bouts = pd.concat([
            bouts[['file', 'bout_id', 'start_frame', c]].rename(columns={c: 'track'})
            for c in ['track_1', 'track_2']
        ]).sort_values(['file', 'track', 'start_frame', 'bout_id'])
        larva_bouts['n'] = larva_bouts.groupby(['file', 'track']).cumcount() + 1
        larva_n = larva_bouts.set_index(['file', 'bout_id', 'track'])['n']
        for c in ['track_1', 'track_2']:
            idx = pd.MultiIndex.from_arrays([bouts['file'], bouts['bout_id'], bouts[c]])
            bouts[f'bout_number_{c}'] = larva_n.reindex(idx).to_numpy()

        keep = bouts[bouts['initial_type'] == 'head_head'].copy()
        keep['hh_bout_number_pair'] = keep.groupby(pair_key).cumcount() + 1

        bout_rows = []
        frame_tables = []

        for track_file, video_bouts in keep.groupby('file', sort=False):

            if track_file not in self.track_data:
                print(f"{track_file} is not in the track data, skipping")
                continue

            df = self.track_data[track_file].copy()
            df.sort_values(by='frame', inplace=True)                               # as interaction_type_bout
            df = df.drop_duplicates(subset=['frame', 'track_id'], keep='last')     # it uses the last row of a larva on a frame
            frames_with_rows = np.sort(df['frame'].unique())                        # frames neither larva has are skipped
            first_frame, last_frame = int(frames_with_rows[0]), int(frames_with_rows[-1])
            xy = {t: d.set_index('frame')[cols] for t, d in df.groupby('track_id')}
            video_all_bouts = bouts[bouts['file'] == track_file]
            video = track_file.replace('.tracks.feather', '')

            for _, b in video_bouts.iterrows():

                t1, t2 = b['track_1'], b['track_2']
                s, e = int(b['start_frame']), int(b['end_frame'])

                # every frame from `window` before the start to `window` after the end (+1 earlier, only for speed)
                frames = np.arange(max(first_frame, s - window - 1), min(last_frame, e + window) + 1)
                A = xy[t1].reindex(frames)
                B = xy[t2].reindex(frames)

                # the nine node-node distances, (track_1 node, track_2 node)
                D = np.column_stack([
                    np.hypot(A[f'x_{p1}'] - B[f'x_{p2}'], A[f'y_{p1}'] - B[f'y_{p2}']).to_numpy()
                    for p1, p2 in node_pairs
                ])
                D_inf = np.where(np.isnan(D), np.inf, D)
                both_present = np.isfinite(D_inf).any(axis=1)
                min_dist = np.where(both_present, D_inf.min(axis=1), np.nan)
                closest = D_inf.argmin(axis=1)
                closest_type = np.array([pair_types[k] if ok else None for k, ok in zip(closest, both_present)],
                                        dtype=object)

                # ---- inside the bout ----
                in_bout = (frames >= s) & (frames <= e)
                observed = in_bout & both_present
                obs_idx = np.flatnonzero(observed)
                labels = list(closest_type[observed])

                # interaction_type_bout's per-frame types: every pair < 1 mm, else the closest pair (< 1.5 mm)
                logged = Counter()
                for j in obs_idx:
                    touching = [pair_types[k] for k in range(9) if D[j, k] < threshold]
                    logged.update(touching if touching else [pair_types[closest[j]]])
                types_match = (all(logged.get(t, 0) == b[t] for t in unified_types)
                               and bool((min_dist[observed] < continue_threshold).all())
                               and int(np.sum(in_bout & ~both_present & np.isin(frames, frames_with_rows))) == 0)

                # contact-type sequence: consecutive frames of the same closest pair merged into one step
                steps, step_frames = [], []
                for lab in labels:
                    if steps and steps[-1] == lab:
                        step_frames[-1] += 1
                    else:
                        steps.append(lab)
                        step_frames.append(1)

                hh_closest_at_start = bool(closest_type[s - frames[0]] == 'head_head')
                starts_hh = bool(steps) and steps[0] == 'head_head'
                hh_phase_s = step_frames[0] / fps if starts_hh else 0.0
                next_type, node_1_next, node_2_next = None, None, None
                if starts_hh and len(steps) > 1:
                    next_type = steps[1]
                    j = obs_idx[step_frames[0]]                 # first frame of the second step
                    node_1_next, node_2_next = node_pairs[closest[j]]
                elif starts_hh:
                    next_type = 'none'

                # ---- why the bout started / ended (previous / next frame that has rows) ----
                k = np.searchsorted(frames_with_rows, s)
                if k == 0:
                    start_reason = 'video_start'
                else:
                    f_prev = frames_with_rows[k - 1]
                    start_reason = ('approach' if (f_prev in xy[t1].index and f_prev in xy[t2].index)
                                    else 'larva_appeared')
                k = np.searchsorted(frames_with_rows, e, side='right')
                if k == len(frames_with_rows):
                    end_reason = 'video_end'
                else:
                    f_next = frames_with_rows[k]
                    end_reason = ('separated' if (f_next in xy[t1].index and f_next in xy[t2].index)
                                  else 'larva_missing')

                type_time = Counter(labels)
                row = {
                    'file': track_file,
                    'video': video,
                    'housing': housing,
                    'condition': condition,
                    'bout_id': b['bout_id'],
                    'track_1': t1,
                    'track_2': t2,
                    'start_frame': s,
                    'end_frame': e,
                    'start_s': s / fps,
                    'end_s': e / fps,
                    'duration': b['duration'],
                    'duration_s': b['duration'] / fps,
                    'n_frames_observed': len(obs_idx),
                    'start_reason': start_reason,
                    'end_reason': end_reason,
                    'bout_number_pair': b['bout_number_pair'],
                    'bout_number_track_1': b['bout_number_track_1'],
                    'bout_number_track_2': b['bout_number_track_2'],
                    'hh_bout_number_pair': b['hh_bout_number_pair'],
                    'prev_bout_gap_s': b['prev_bout_gap_s'],
                    'next_bout_gap_s': b['next_bout_gap_s'],
                    'next_bout_initial_type': b['next_bout_initial_type'],
                    'hh_closest_at_start': hh_closest_at_start,
                    'sequence': '>'.join(steps),
                    'sequence_s': ';'.join(f'{n / fps:g}' for n in step_frames),
                    'n_steps': len(steps),
                    'hh_phase_s': hh_phase_s,
                    'next_type': next_type,
                    'track_1_node_next': node_1_next,
                    'track_2_node_next': node_2_next,
                }
                for t in unified_types:
                    row[f'time_{t}_s'] = type_time.get(t, 0) / fps
                row['initial_type'] = b['initial_type']
                row['predominant_type'] = b['predominant_type']
                for t in unified_types:
                    row[t] = b[t]
                row['types_match'] = types_match
                bout_rows.append(row)

                # ---- both larvae, frame by frame, before / during / after ----
                other_bout = np.zeros(len(frames), dtype=bool)
                same_pair = video_all_bouts[(video_all_bouts['track_1'] == t1) & (video_all_bouts['track_2'] == t2)
                                            & (video_all_bouts['bout_id'] != b['bout_id'])]
                for o_s, o_e in zip(same_pair['start_frame'], same_pair['end_frame']):
                    other_bout |= (frames >= o_s) & (frames <= o_e)

                phase = np.where(frames < s, 'pre', np.where(frames > e, 'post', 'during'))

                for track, partner, own, own_i in [(t1, t2, A, 0), (t2, t1, B, 1)]:
                    speed = np.hypot(own['x_body'].diff(), own['y_body'].diff()).to_numpy() * fps
                    table = pd.DataFrame({
                        'file': track_file,
                        'video': video,
                        'housing': housing,
                        'condition': condition,
                        'bout_id': b['bout_id'],
                        'track_id': track,
                        'partner_id': partner,
                        'frame': frames,
                        'time_s': frames / fps,
                        'phase': phase,
                        'rel_start': frames - s,
                        'rel_end': frames - e,
                        'own_present': own['x_body'].notna().to_numpy(),
                        'both_present': both_present,
                        'in_other_bout': other_bout,
                        'speed': speed,
                        'min_dist': min_dist,
                        'contact': np.where(both_present, min_dist < threshold, False),
                        'closest_type': closest_type,
                        'own_node': [node_pairs[k][own_i] if ok else None for k, ok in zip(closest, both_present)],
                        'partner_node': [node_pairs[k][1 - own_i] if ok else None for k, ok in zip(closest, both_present)],
                    })
                    for c in cols:
                        table[c] = own[c].to_numpy()
                    frame_tables.append(table[table['frame'] >= s - window])   # drop the frame only used for speed

        bout_df = pd.DataFrame(bout_rows)
        frame_df = pd.concat(frame_tables, ignore_index=True) if frame_tables else pd.DataFrame()

        suffix = f"_{self.shorten_duration}" if self.use_shorten and self.shorten_duration is not None else ""
        bout_path = os.path.join(self.directory, f"head_interaction_bouts{suffix}.csv")
        frame_path = os.path.join(self.directory, f"head_interaction_kinematics_window{window}{suffix}.csv")
        bout_df.to_csv(bout_path, index=False)
        frame_df.to_csv(frame_path, index=False)

        if bout_df.empty:
            print("No bouts start with head-head contact")
        else:
            print(f"{len(bout_df)} of {len(bouts)} bouts start head-head "
                  f"({int(bout_df['hh_closest_at_start'].sum())} with head-head also the closest pair) "
                  f"in {bout_df['file'].nunique()} files")
            if not bout_df['types_match'].all():
                print(f"WARNING: {int((~bout_df['types_match']).sum())} bouts do not match interaction_type_bout "
                      f"frame by frame - were `bouts` made from the same track data?")
        print(f"Saved: {bout_path}\n       {frame_path}")

        return bout_df, frame_df



    # METHOD HEAD_HEAD_INTERACTIONS: EVERY BOUT THAT STARTS HEAD-HEAD OR HEAD-TAIL - BOTH LARVAE, SECOND BY SECOND,
    # FOR `window` S FROM THE FIRST CONTACT FRAME

    def head_head_interactions(self, window=10):

        """
        Bouts are detected by interaction_type_bout()'s own code, but with 1 mm only: a bout starts on a frame
        where any node-node distance is < 1 mm and ends as soon as none is (no 1.5 mm continuation here).
        interaction_type_bout.csv is not written or changed by this method.

        first_interaction  Y = the pair's first bout in the video, counted over ALL bouts (any contact type); N = not
        initiation         closest node pair on the bout's first frame: h-h or h-t. Bouts that start with any other
                           pair are not in the output (they still count for first_interaction)

        head-head-interactions.csv - one row per kept bout x larva x frame, first contact frame (time 0) to +window
            file, interaction_id (bout number within the file), first_interaction, initiation
            interaction_frame  first contact frame of the bout = time 0 (frames = s at 1 fps)
            interaction_duration  frames (= s) the bout lasted: first contact frame to the last frame with any
                               node-node distance < 1 mm, both included (not limited by `window`)
            track_id
            node_at_start      this larva's node in the initiating pair (h-t: 'head' = its head touched the other's tail)
            rel_time_s, frame  0 ... window
            speed_tail         tail displacement from the previous frame (mm/frame = mm/s at 1 fps)
            approach_angle     angle between this larva's body->head vector and the vector from its head to the
                               other larva's closest node (0 deg = pointing at it)
            distance_from_0    distance of this larva's head from where its head was at time 0 (mm)
            in_contact         Y = any node-node distance < 1 mm on this frame, N = not; empty if a larva has no row
            contact_type       closest node pair while in_contact (e.g. head_head, body_head); empty otherwise

        Frames where a larva has no row (e.g. removed by digging_mask) stay in the table with empty measures;
        frames after the end of the data are not in the table.
        Run after digging_mask() + conversion() (+ filtering_files(), as for interaction_type_bout).
        """

        threshold = 1.0  # contact = any node-node distance < 1 mm: starts a bout, continues it, and is in_contact

        parts = ['head', 'body', 'tail']
        node_pairs = list(itertools.product(parts, parts))        # (track_1 node, track_2 node), as interaction_type_bout
        pair_types = ['_'.join(sorted(p)) for p in node_pairs]   # as unify_interaction_type
        cols = [f'{c}_{p}' for p in parts for c in ('x', 'y')]
        initiation_names = {'head_head': 'h-h', 'head_tail': 'h-t'}

        columns = [
            'file', 'interaction_id', 'first_interaction', 'initiation', 'interaction_frame', 'interaction_duration',
            'track_id', 'node_at_start', 'rel_time_s', 'frame',
            'speed_tail', 'approach_angle', 'distance_from_0', 'in_contact', 'contact_type',
        ]

        # interaction_type_bout's logic with the continuation distance set to 1 mm too
        bouts = self.interaction_type_bout(continue_threshold=threshold, save=False)

        # first / not first: counted over ALL bouts of the pair (any contact type)
        bouts = bouts.sort_values(['file', 'start_frame', 'bout_id']).reset_index(drop=True)
        bouts['bout_number_pair'] = bouts.groupby(['file', 'track_1', 'track_2']).cumcount() + 1

        tables = []
        n_bouts = 0

        for track_file, video_bouts in bouts.groupby('file', sort=False):

            if track_file not in self.track_data:
                print(f"{track_file} is not in the track data, skipping")
                continue

            df = self.track_data[track_file].copy()
            df.sort_values(by='frame', inplace=True)                               # as interaction_type_bout
            df = df.drop_duplicates(subset=['frame', 'track_id'], keep='last')     # it uses the last row of a larva on a frame
            last_frame = int(df['frame'].max())
            xy = {t: d.set_index('frame')[cols] for t, d in df.groupby('track_id')}

            for _, b in video_bouts.iterrows():

                t1, t2 = b['track_1'], b['track_2']
                s = int(b['start_frame'])

                # first contact frame to +window (one frame earlier, only for the speed at time 0)
                frames = np.arange(s - 1, min(s + window, last_frame) + 1)
                i0 = 1  # position of the first contact frame in `frames`
                A = xy[t1].reindex(frames)
                B = xy[t2].reindex(frames)

                # the nine node-node distances, (track_1 node, track_2 node)
                D = np.column_stack([
                    np.hypot(A[f'x_{p1}'] - B[f'x_{p2}'], A[f'y_{p1}'] - B[f'y_{p2}']).to_numpy()
                    for p1, p2 in node_pairs
                ])
                D_inf = np.where(np.isnan(D), np.inf, D)
                both_present = np.isfinite(D_inf).any(axis=1)
                min_dist = D_inf.min(axis=1)
                closest = D_inf.argmin(axis=1)
                closest_type = np.array([pair_types[k] for k in closest], dtype=object)

                # how the bout was initiated: closest node pair on its first frame
                if not both_present[i0] or closest_type[i0] not in initiation_names:
                    continue
                n_bouts += 1
                nodes_at_start = node_pairs[closest[i0]]   # (track_1 node, track_2 node)

                contact = both_present & (min_dist < threshold)
                in_contact = np.where(both_present, np.where(contact, 'Y', 'N'), None)
                contact_type = np.where(contact, closest_type, None)

                for track, own, other, own_i in [(t1, A, B, 0), (t2, B, A, 1)]:

                    # tail displacement from the previous frame
                    speed_tail = np.hypot(own['x_tail'].diff(), own['y_tail'].diff()).to_numpy()

                    # approach angle: own body->head vs own head->the other larva's node closest to this head
                    head_x = own['x_head'].to_numpy()
                    head_y = own['y_head'].to_numpy()
                    v1_x = head_x - own['x_body'].to_numpy()
                    v1_y = head_y - own['y_body'].to_numpy()
                    to_x = np.column_stack([other[f'x_{p}'].to_numpy() - head_x for p in parts])
                    to_y = np.column_stack([other[f'y_{p}'].to_numpy() - head_y for p in parts])
                    to_dist = np.hypot(to_x, to_y)
                    k = np.where(np.isnan(to_dist), np.inf, to_dist).argmin(axis=1)
                    rows = np.arange(len(frames))
                    v2_x = to_x[rows, k]
                    v2_y = to_y[rows, k]
                    dot = v1_x * v2_x + v1_y * v2_y
                    mag = np.hypot(v1_x, v1_y) * np.hypot(v2_x, v2_y)
                    with np.errstate(invalid='ignore', divide='ignore'):
                        cos = np.clip(np.where(mag > 0, dot / mag, np.nan), -1, 1)
                    approach_angle = np.degrees(np.arccos(cos))

                    # distance of the head from where it was on the first contact frame
                    distance_from_0 = np.hypot(head_x - head_x[i0], head_y - head_y[i0])

                    table = pd.DataFrame({
                        'file': track_file,
                        'interaction_id': b['bout_id'],
                        'first_interaction': 'Y' if b['bout_number_pair'] == 1 else 'N',
                        'initiation': initiation_names[closest_type[i0]],
                        'interaction_frame': s,
                        'interaction_duration': b['duration'],
                        'track_id': track,
                        'node_at_start': nodes_at_start[own_i],
                        'rel_time_s': frames - s,
                        'frame': frames,
                        'speed_tail': speed_tail,
                        'approach_angle': approach_angle,
                        'distance_from_0': distance_from_0,
                        'in_contact': in_contact,
                        'contact_type': contact_type,
                    })
                    tables.append(table[table['frame'] >= s])   # drop the frame only used for speed

        result_df = pd.concat(tables, ignore_index=True)[columns] if tables else pd.DataFrame(columns=columns)

        suffix = f"_{self.shorten_duration}" if self.use_shorten and self.shorten_duration is not None else ""
        path = os.path.join(self.directory, f"head-head-interactions{suffix}.csv")
        result_df.to_csv(path, index=False)

        if result_df.empty:
            print("No bouts start with head-head or head-tail contact")
        else:
            per_bout = result_df.drop_duplicates(['file', 'interaction_id'])
            print(f"{n_bouts} of {len(bouts)} bouts start head-head or head-tail "
                  f"({int((per_bout['initiation'] == 'h-h').sum())} h-h, {int((per_bout['initiation'] == 'h-t').sum())} h-t; "
                  f"{int((per_bout['first_interaction'] == 'Y').sum())} are the pair's first interaction)")
        print(f"Saved: {path}")

        return result_df




if __name__ == "__main__":

    directories = [
        "/Volumes/lab-windingm/home/users/cochral/LRS/AttractionRig/analysis/social-isolation/head-head/2/agarose-plates/group-housed/fed-fed",
        "/Volumes/lab-windingm/home/users/cochral/LRS/AttractionRig/analysis/social-isolation/head-head/2/agarose-plates/group-housed/fed-starved",
        "/Volumes/lab-windingm/home/users/cochral/LRS/AttractionRig/analysis/social-isolation/head-head/2/agarose-plates/group-housed/starved-starved",
        "/Volumes/lab-windingm/home/users/cochral/LRS/AttractionRig/analysis/social-isolation/head-head/2/agarose-plates/socially-isolated/fed-fed",
        "/Volumes/lab-windingm/home/users/cochral/LRS/AttractionRig/analysis/social-isolation/head-head/2/agarose-plates/socially-isolated/fed-starved",
        "/Volumes/lab-windingm/home/users/cochral/LRS/AttractionRig/analysis/social-isolation/head-head/2/agarose-plates/socially-isolated/starved-starved",

    ]



    for directory in directories:

        print(f"\nProcessing: {directory}")

        analysis = FedStarvedAnalysis(directory)

        #### SHORTEN VIDEOS; REMOVE DIGGING AND CONVERT TO MM

        analysis.shorten(frame=1800)
        analysis.digging_mask()
        analysis.conversion()

        #### BASIC BEHAVIOUR ANALYSIS

        # analysis.euclidean_distance()
        # analysis.speed()
        # analysis.nearest_neighbour()

        #### DO THEY MEET AND INTERACT?

        # analysis.ethograms() 
        # analysis.probability_of_contact() 

        #### FILTERING FILES FOR INTERACTIONS

        analysis.filtering_files(filtering_for='touching')

        #### WHAT DO CONTACTS LOOK LIKE?

        # analysis.interaction_types_closest() 
        # analysis.interaction_type_bout()

        #### HEAD-HEAD FILTER CONTACTS

        touching = copy.copy(analysis)   # all the touching files, before the head-head filter removes any (used in EXPLORING INTERACTIONS)
        analysis.filtering_first_head_head(contact_threshold=1, end_threshold=1.5)
        analysis.head_head_contacts_kinematics(contact_threshold=1, end_threshold=1.5, window=10, stop_at_next_contact=False)
        # analysis.head_head_contacts_kinematics(contact_threshold=1, end_threshold=1.5, window=60, stop_at_next_contact=False)



        ## EXPLORING INTERACTIONSS

        # head_body = copy.copy(touching)
        # head_body.filtering_first_head_body(contact_threshold=1, end_threshold=1.5)
        # head_body.head_body_contacts_kinematics(contact_threshold=1, end_threshold=1.5, window=10, stop_at_next_contact=False)
        # head_body.head_body_contacts_kinematics(contact_threshold=1, end_threshold=1.5, window=60, stop_at_next_contact=False)

        # head_tail = copy.copy(touching)
        # head_tail.filtering_first_head_tail(contact_threshold=1, end_threshold=1.5)
        # head_tail.head_tail_contacts_kinematics(contact_threshold=1, end_threshold=1.5, window=10, stop_at_next_contact=False)
        # head_tail.head_tail_contacts_kinematics(contact_threshold=1, end_threshold=1.5, window=60, stop_at_next_contact=False)



        # analysis.head_head_contacts_kinematics_over_time_nocontacts_2(contact_threshold=1, end_threshold=1.5, window=10)  # every file, no first head-head filter

        #### FIGURES NEED TO DECIDE WHAT OCCURING HERE 

        # analysis.trajectory(window=20)
        # analysis.trajectory(proximity_threshold=1.5, window=10)
        # analysis.trajectory(proximity_threshold=1.5, window=30)
        # analysis.trajectory(proximity_threshold=1.5, window=60)
        # analysis.trajectory_before(proximity_threshold=1.5, window=10)
        # analysis.trajectory_before(proximity_threshold=1.5, window=30)
        # analysis.trajectory_before(proximity_threshold=1.5, window=60)

        # analysis.trajectory_figures(proximity_threshold=1.5, window=10)
        # analysis.trajectories_before_figures(proximity_threshold=1.5, window=60)






     
  
