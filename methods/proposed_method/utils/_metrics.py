import math

import numpy as np

def calculate_angle_change(line):
    coords = list(line.coords)
    ix = len(coords) // 2
    p1, p2, p3 = coords[0], coords[ix], coords[-1]

    # Calculate the direction vectors of the segments
    v1 = (p2[0] - p1[0], p2[1] - p1[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])

    # Calculate the angle between the vectors
    angle1 = math.atan2(v1[1], v1[0])
    angle2 = math.atan2(v2[1], v2[0])

    # Calculate the change in angle
    angle_change = abs(angle2 - angle1)
    if angle_change > math.pi:
        angle_change = 2 * math.pi - angle_change
    angle_change = math.degrees(angle_change)
    return angle_change

    return max_angle_change * 180


def calculate_bearing(start, end):
    start_lat, start_lon = start
    end_lat, end_lon = end
    delta_lon = end_lon - start_lon
    x = math.sin(math.radians(delta_lon)) * math.cos(math.radians(end_lat))
    y = math.cos(math.radians(start_lat)) * math.sin(math.radians(end_lat)) - \
        math.sin(math.radians(start_lat)) * math.cos(math.radians(end_lat)) * math.cos(math.radians(delta_lon))
    initial_bearing = math.atan2(x, y)
    initial_bearing = math.degrees(initial_bearing)
    compass_bearing = (initial_bearing + 360) % 360
    if compass_bearing > 180:
        compass_bearing = 180 - compass_bearing
    return compass_bearing


def find_closest_point(T, x, y):
    T = np.array(T)
    distances = (T[:, 0] - x) ** 2 + (T[:, 1] - y) ** 2
    closest_index = np.argmin(distances)
    return closest_index


def point_to_segment_signed_distance(x1, y1, x2, y2, px, py):
    # Convert points to numpy arrays
    A = np.array([x1, y1])
    B = np.array([x2, y2])
    P = np.array([px, py])

    # Vector AB
    AB = B - A
    # Vector AP
    AP = P - A
    # Projection of AP onto AB
    projection_length = np.dot(AP, AB) / np.linalg.norm(AB)
    projection_vector = (projection_length / np.linalg.norm(AB)) * AB

    # Projection point on the line segment
    projection_point = A + projection_vector

    # Distance from P to the projection point
    distance = np.linalg.norm(P - projection_point)

    # Calculate signed distance
    cross_product = np.cross(AB, AP)
    if cross_product >= 0:
        sign = 1
    else:
        sign = -1

    return distance, sign


def lateral_sdistance(T, c):
    x, y = c
    closest_index = find_closest_point(T, x, y)
    segments_to_check = []
    if closest_index > 0:
        segments_to_check.append((T[closest_index - 1], T[closest_index]))
    if closest_index < len(T) - 1:
        segments_to_check.append((T[closest_index], T[closest_index + 1]))

    min_distance = float('inf')
    signed_distance = 0  # Initialize the signed distance

    for segment in segments_to_check:
        (x1, y1), (x2, y2) = segment
        distance, sign = point_to_segment_signed_distance(x1, y1, x2, y2, x, y)

        if distance < min_distance:
            min_distance = distance
            signed_distance = sign * distance

    return closest_index, signed_distance


def frenet_coord(coord, cl):
    r, d = lateral_sdistance(cl, coord)
    s = np.sum(np.sqrt((cl[1:r + 1, 0] - cl[:r, 0]) ** 2 + (cl[1:r + 1, 1] - cl[:r, 1]) ** 2))
    return (s, d)


def segment_distance(coords):
    return np.sum(np.sqrt(np.sum(np.diff(np.array(coords), axis=0) ** 2, axis=1)))
